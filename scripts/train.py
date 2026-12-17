#!/usr/bin/env python3
"""Train ThermoPrior (or ablation / ensemble control variants) on MegaScale."""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from thermoprior.data_utils import compute_megascale_metrics, load_megascale_domains
from thermoprior.losses import compute_field_loss, set_seed
from thermoprior.model import (
    DEFAULT_BRANCHES,
    SEQ_STRUCT_BRANCHES,
    ThermoPriorModel,
    resolve_branch_mpnn_paths,
)


@torch.no_grad()
def evaluate_split(
    model: ThermoPriorModel,
    domains: List[Dict],
    esm_cache: Optional[Dict],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate ThermoPrior on a MegaScale split (validation or test)."""
    model.eval()
    need_esm = any(b in model.branches for b in SEQ_STRUCT_BRANCHES)
    s_preds: Dict[str, np.ndarray] = {}
    s_targets: Dict[str, np.ndarray] = {}
    b_preds: Dict[str, Dict[str, np.ndarray]] = {b: {} for b in model.branches}

    for d in domains:
        w = d["wt_name"]
        X = d["X"].to(device)
        S = d["S"].to(device)
        mask = d["mask"].to(device)
        ch_M = d["chain_M"].to(device)
        r_idx = d["residue_idx"].to(device)
        ch_e = d["chain_encoding_all"].to(device)

        esm_l30 = esm_cache["wt_embeds"][w].to(device) if (need_esm and esm_cache is not None) else None
        out = model(X, S, mask, ch_M, r_idx, ch_e, esm_l30=esm_l30)
        ddg_mat = model.predict_ddg_matrix(out["h"], S[0])

        s_pos = d["single_pos"].to(device)
        s_mt = d["single_mt"].to(device)
        s_preds[w] = ddg_mat[s_pos, s_mt].cpu().numpy()
        s_targets[w] = d["single_ddG"].numpy()

        for b in model.branches:
            mat_b = model.predict_ddg_matrix(out["branch_h"][b], S[0])
            b_preds[b][w] = mat_b[s_pos, s_mt].cpu().numpy()

    metrics = compute_megascale_metrics(s_preds, s_targets)
    for b in model.branches:
        bm = compute_megascale_metrics(b_preds[b], s_targets)
        metrics[f"branch_{b}_med_sp"] = bm["median_spearman"]
        metrics[f"branch_{b}_mean_sp"] = bm["mean_spearman"]
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ThermoPrior on MegaScale single-mutation stability data.")
    parser.add_argument("--exp_name", type=str, default="thermoprior_seed45")
    parser.add_argument("--megascale_dir", type=str, required=True, help="Path to MegaScale dataset directory.")
    parser.add_argument("--mpnn_dir", type=str, required=True, help="Directory with ProteinMPNN vanilla_model_weights (v_48_010.pt, v_48_020.pt, v_48_030.pt).")
    parser.add_argument("--cache_dir", type=str, default="cache/esm2", help="Directory containing ESM-2 tail, LM head, and MegaScale L30 caches.")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Root directory for checkpoints and metrics.")

    # Architecture flags (defaults match paper ThermoPrior)
    parser.add_argument("--branches", type=str, default=",".join(DEFAULT_BRANCHES), help="Comma-separated branch list.")
    parser.add_argument("--no_prior", action="store_true", help="Ablation: disable frozen-head Boltzmann priors (BPRF).")
    parser.add_argument("--uniform_mpnn_020", action="store_true", help="Ablation: initialize all branches from ProteinMPNN 0.20 A.")
    parser.add_argument("--no_geo_all", action="store_true", help="Ablation: disable 38-dimensional local backbone geometry encoder.")
    parser.add_argument("--flat_dim", type=int, default=128)
    parser.add_argument("--head_hidden", type=int, default=512)
    parser.add_argument("--adapter_dropout", type=float, default=0.50)
    parser.add_argument("--head_dropout", type=float, default=0.15)
    parser.add_argument("--learnable_branch_weights", action="store_true", help="Learn softmax weights across branches instead of uniform averaging.")

    # Optimization & loss hyperparameters (paper defaults)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--epochs", type=int, default=85)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--min_ckpt_epoch", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mpnn_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=2e-3)
    parser.add_argument("--lambda_ens", type=float, default=0.50)
    parser.add_argument("--lambda_corr", type=float, default=0.30)
    parser.add_argument("--lambda_pair", type=float, default=0.15)
    parser.add_argument("--lambda_site", type=float, default=0.20)
    parser.add_argument("--lambda_anc", type=float, default=0.01)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    branches = tuple(b.strip() for b in args.branches.split(",") if b.strip())
    need_esm = any(b in branches for b in SEQ_STRUCT_BRANCHES)
    use_boltz = not args.no_prior
    fix_branch_weights = not args.learnable_branch_weights

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[{args.exp_name}] Device: {device} ({dev_name}) | Branches: {branches}")

    esm_tr = esm_va = esm_te = None
    if need_esm:
        esm_tr = torch.load(os.path.join(args.cache_dir, "megascale_train_esm2_l30.pt"), map_location="cpu", weights_only=False)
        esm_va = torch.load(os.path.join(args.cache_dir, "megascale_val_esm2_l30.pt"), map_location="cpu", weights_only=False)
        esm_te = torch.load(os.path.join(args.cache_dir, "megascale_test_esm2_l30.pt"), map_location="cpu", weights_only=False)

    train_domains = load_megascale_domains(args.megascale_dir, split="train")
    val_domains = load_megascale_domains(args.megascale_dir, split="val")
    test_domains = load_megascale_domains(args.megascale_dir, split="test")
    print(
        f"[{args.exp_name}] Loaded MegaScale: "
        f"train={len(train_domains)} ({sum(len(d['single_ddG']) for d in train_domains)} muts) | "
        f"val={len(val_domains)} ({sum(len(d['single_ddG']) for d in val_domains)} muts) | "
        f"test={len(test_domains)} ({sum(len(d['single_ddG']) for d in test_domains)} muts)"
    )

    mpnn_default, branch_mpnn_paths = resolve_branch_mpnn_paths(args.mpnn_dir, uniform_020=args.uniform_mpnn_020)
    esm_tail_path = os.path.join(args.cache_dir, "esm2_tail_layers25_32.pt") if need_esm else None
    esm_lm_path = os.path.join(args.cache_dir, "esm2_lm_head.pt") if (need_esm and use_boltz) else None

    model = ThermoPriorModel(
        mpnn_weights_path=mpnn_default,
        esm_tail_state_or_path=esm_tail_path,
        branches=branches,
        branch_mpnn_paths=branch_mpnn_paths,
        flat_dim=args.flat_dim,
        adapter_dropout=args.adapter_dropout,
        head_dropout=args.head_dropout,
        head_hidden=args.head_hidden,
        use_geo_all=not args.no_geo_all,
        use_boltz_readout=use_boltz,
        esm_lm_head_state_or_path=esm_lm_path,
        fix_branch_weights=fix_branch_weights,
    ).to(device)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.exp_name}] Trainable parameters: {n_trainable / 1e6:.2f}M")

    mpnn_params = model.mpnn_parameters()
    mpnn_ids = {id(p) for p in mpnn_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in mpnn_ids]
    optimizer = torch.optim.AdamW(
        [{"params": mpnn_params, "lr": args.mpnn_lr}, {"params": other_params, "lr": args.lr}],
        betas=(0.9, 0.98),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=8, min_lr=5e-6
    )

    exp_out_dir = os.path.join(args.output_dir, args.exp_name)
    os.makedirs(exp_out_dir, exist_ok=True)
    best_val_score, best_epoch, no_improve = -1e9, 0, 0

    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k in trainable_keys}

    def update_ema():
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k in trainable_keys:
                    ema_state[k].mul_(args.ema_decay).add_(v.detach(), alpha=1.0 - args.ema_decay)

    def swap_to_ema():
        backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in trainable_keys}
        with torch.no_grad():
            sd = model.state_dict()
            for k in trainable_keys:
                sd[k].copy_(ema_state[k])
        return backup

    def restore_from_backup(backup):
        with torch.no_grad():
            sd = model.state_dict()
            for k, v in backup.items():
                sd[k].copy_(v)

    ckpt_args = {
        "exp_name": args.exp_name,
        "branches": ",".join(branches),
        "use_boltz_readout": use_boltz,
        "uniform_mpnn_020": args.uniform_mpnn_020,
        "no_geo_all": args.no_geo_all,
        "fix_branch_weights": fix_branch_weights,
        "flat_dim": args.flat_dim,
        "head_hidden": args.head_hidden,
        "adapter_dropout": args.adapter_dropout,
        "head_dropout": args.head_dropout,
        "seed": args.seed,
        "no_esm_k8": True,
        "singles_only": True,
    }

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = np.random.permutation(len(train_domains))
        ep_loss_sum = 0.0

        for idx in order:
            d = train_domains[idx]
            w = d["wt_name"]
            X = d["X"].to(device)
            S = d["S"].to(device)
            mask = d["mask"].to(device)
            ch_M = d["chain_M"].to(device)
            r_idx = d["residue_idx"].to(device)
            ch_e = d["chain_encoding_all"].to(device)
            s_pos = d["single_pos"].to(device)
            s_mt = d["single_mt"].to(device)
            s_ddg = d["single_ddG"].to(device)
            s_cens = torch.zeros_like(s_ddg, dtype=torch.bool)
            L_dom = S.shape[1]

            esm_l30 = esm_tr["wt_embeds"][w].to(device) if need_esm else None
            out = model(X, S, mask, ch_M, r_idx, ch_e, esm_l30=esm_l30)

            ddg_mat = model.predict_ddg_matrix(out["h"], S[0])
            pred_ens = ddg_mat[s_pos, s_mt]
            loss_ens = compute_field_loss(
                pred_ens, s_ddg, s_pos, s_cens, L_dom,
                lambda_corr=args.lambda_corr, lambda_pair=args.lambda_pair, lambda_site=args.lambda_site,
            )

            if len(branches) > 1:
                loss_branches = torch.tensor(0.0, device=device)
                for b in branches:
                    mat_b = model.predict_ddg_matrix(out["branch_h"][b], S[0])
                    pred_b = mat_b[s_pos, s_mt]
                    loss_branches = loss_branches + compute_field_loss(
                        pred_b, s_ddg, s_pos, s_cens, L_dom,
                        lambda_corr=args.lambda_corr, lambda_pair=args.lambda_pair, lambda_site=args.lambda_site,
                    )
                loss_field_total = args.lambda_ens * loss_ens + loss_branches
            else:
                loss_field_total = loss_ens

            loss_anc = (args.lambda_anc * float(len(branches))) * model.mpnn_anchor_l2_loss()
            total_loss = loss_field_total + loss_anc

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            clip_norm = 2.0 * (len(branches) ** 0.5)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer.step()
            update_ema()

            ep_loss_sum += total_loss.item()

        backup = swap_to_ema() if epoch >= 5 else None
        val_m = evaluate_split(model, val_domains, esm_va, device)
        val_score = (
            0.35 * val_m["median_spearman"]
            + 0.35 * val_m["mean_spearman"]
            + 0.30 * val_m["overall_spearman"]
            - 0.08 * val_m["rmse"]
        )
        scheduler.step(val_score)

        dt = time.time() - t0
        b_sp_str = " ".join(f"{b}={val_m[f'branch_{b}_med_sp']:.4f}" for b in branches)
        print(
            f"Ep {epoch:03d} ({dt:4.1f}s) | loss={ep_loss_sum / len(train_domains):.4f} | "
            f"VAL med={val_m['median_spearman']:.4f} all={val_m['overall_spearman']:.4f} "
            f"rmse={val_m['rmse']:.4f} | [{b_sp_str}]"
        )

        if epoch >= args.min_ckpt_epoch:
            if val_score > best_val_score:
                best_val_score, best_epoch, no_improve = val_score, epoch, 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model": {k: v.cpu() for k, v in model.state_dict().items()},
                        "args": ckpt_args,
                        "val_metrics": val_m,
                    },
                    os.path.join(exp_out_dir, "best.pt"),
                )
            else:
                no_improve += 1

        if backup is not None:
            restore_from_backup(backup)

        if epoch >= args.min_ckpt_epoch and no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_score={best_val_score:.4f})")
            break

    best_ckpt = torch.load(os.path.join(exp_out_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    test_m = evaluate_split(model, test_domains, esm_te, device)
    print(f"\n================ [{args.exp_name}] BEST EPOCH {best_epoch} TEST RESULTS ================")
    for k, v in test_m.items():
        print(f"  {k:24s}: {v:.4f}" if isinstance(v, float) else f"  {k:24s}: {v}")
    with open(os.path.join(exp_out_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"best_epoch": best_epoch, "val": best_ckpt["val_metrics"], "test": test_m, "args": ckpt_args},
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
