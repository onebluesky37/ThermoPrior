#!/usr/bin/env python3
"""Evaluate ThermoPrior on MegaScale, ten external stability benchmarks, Ssym antisymmetry, and Domainome."""

import argparse
import json
import logging
import os
import sys
import time
import types
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from thermoprior.data_utils import compute_megascale_metrics, load_megascale_domains
from thermoprior.esm_utils import DEFAULT_ESM2_MODEL, Esm2Encoder
from thermoprior.model import SEQ_STRUCT_BRANCHES, ThermoPriorModel, load_thermoprior_checkpoint


def _register_spurs_dataset_stubs(spurs_root: str) -> None:
    """Register lightweight package stubs to import SPURS dataset loaders without Hydra/Lightning."""
    if spurs_root not in sys.path:
        sys.path.insert(0, spurs_root)
    spurs_pkg = types.ModuleType("spurs")
    spurs_pkg.__path__ = [os.path.join(spurs_root, "spurs")]
    spurs_utils = types.ModuleType("spurs.utils")
    spurs_utils.get_logger = lambda name=__name__: logging.getLogger(name)
    spurs_pkg.utils = spurs_utils
    spurs_dm = types.ModuleType("spurs.datamodules")
    spurs_dm.__path__ = [os.path.join(spurs_root, "spurs/datamodules")]
    spurs_ds = types.ModuleType("spurs.datamodules.datasets")
    spurs_ds.__path__ = [os.path.join(spurs_root, "spurs/datamodules/datasets")]
    sys.modules["spurs"] = spurs_pkg
    sys.modules["spurs.utils"] = spurs_utils
    sys.modules["spurs.datamodules"] = spurs_dm
    sys.modules["spurs.datamodules.datasets"] = spurs_ds
    for mod_name in (
        "lmdb",
        "atom3d",
        "atom3d.datasets",
        "spurs.datamodules.datasets.LMDBDataset",
        "spurs.datamodules.datasets.batch",
        "spurs.datamodules.datasets.data_utils",
    ):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.LMDBDataset = object
            m.CoordBatchConverter = object
            m.Alphabet = object
            sys.modules[mod_name] = m


@torch.no_grad()
def evaluate_megascale_test(
    model: ThermoPriorModel,
    encoder: Optional[Esm2Encoder],
    megascale_dir: str,
    device: torch.device,
    esm_test_cache_path: Optional[str] = None,
) -> Dict[str, object]:
    """Evaluate MegaScale test split (28 domains: pooled, median, natural/de novo, and AUPRC)."""
    need_esm = any(b in model.branches for b in SEQ_STRUCT_BRANCHES)
    esm_cache = (
        torch.load(esm_test_cache_path, map_location="cpu", weights_only=False)
        if (need_esm and esm_test_cache_path and os.path.exists(esm_test_cache_path))
        else None
    )
    domains = load_megascale_domains(megascale_dir, split="test")
    s_preds, s_targets = {}, {}
    nat_rhos, denovo_rhos = [], []

    for d in domains:
        w = d["wt_name"]
        X = d["X"].to(device)
        S = d["S"].to(device)
        mask = d["mask"].to(device)
        ch_M = d["chain_M"].to(device)
        r_idx = d["residue_idx"].to(device)
        ch_e = d["chain_encoding_all"].to(device)

        esm_l30 = None
        if need_esm:
            if esm_cache is not None and w in esm_cache["wt_embeds"]:
                esm_l30 = esm_cache["wt_embeds"][w].to(device)
            else:
                esm_l30 = encoder.encode_l30(d["wt_seq"])

        out = model(X, S, mask, ch_M, r_idx, ch_e, esm_l30=esm_l30)
        ddg_mat = model.predict_ddg_matrix(out["h"], S[0])
        p = ddg_mat[d["single_pos"].to(device), d["single_mt"].to(device)].cpu().numpy()
        y = d["single_ddG"].numpy()
        s_preds[w] = p
        s_targets[w] = y

        sr = float(spearmanr(p, y).statistic)
        is_denovo = (".pdb" in w and "_" in w and ("HEEH" in w or "EEHEE" in w or "EHEE" in w or "HHH" in w or "r" in w.split("_")[0]))
        if not np.isnan(sr):
            (denovo_rhos if is_denovo else nat_rhos).append(sr)

    metrics = compute_megascale_metrics(s_preds, s_targets)
    if nat_rhos:
        metrics["natural_median_spearman"] = float(np.median(nat_rhos))
    if denovo_rhos:
        metrics["denovo_median_spearman"] = float(np.median(denovo_rhos))
    return metrics


@torch.no_grad()
def evaluate_spurs_dataset(
    model: ThermoPriorModel,
    encoder: Optional[Esm2Encoder],
    dataset,
    ds_name: str,
    device: torch.device,
    per_domain: bool = False,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    """Evaluate ThermoPrior zero-shot on a SPURS external stability dataset or Domainome."""
    need_esm = any(b in model.branches for b in SEQ_STRUCT_BRANCHES)
    all_preds, all_tgts, dom_spearmans = [], [], []
    n_skipped = 0
    t0 = time.time()

    for i in range(len(dataset)):
        try:
            prot = dataset[i]
        except Exception:
            n_skipped += 1
            continue

        app = prot["append_tensors"]
        valid_rows = (app[:, :21].sum(dim=-1) > 0.5) & (app[:, 21:].sum(dim=-1) > 0.5)
        if not valid_rows.any():
            continue

        mut_ids = torch.as_tensor(prot["mut_ids"], dtype=torch.long)[valid_rows]
        ddg_true = prot["ddG"].view(-1)[valid_rows].float()
        wt_idx = app[valid_rows, :21].argmax(dim=-1)
        mt_idx = app[valid_rows, 21:].argmax(dim=-1)
        valid_aa = (wt_idx < 20) & (mt_idx < 20) & (~torch.isnan(ddg_true))
        if not valid_aa.any():
            continue
        mut_ids = mut_ids[valid_aa]
        wt_idx = wt_idx[valid_aa]
        mt_idx = mt_idx[valid_aa]
        ddg_true = ddg_true[valid_aa]

        seq = prot["seq"]
        X = prot["X"].to(device)
        S = prot["S"].to(device)
        mask = prot["mask"].to(device)
        ch_M = prot["chain_M"].to(device)
        r_idx = prot["residue_idx"].to(device)
        ch_e = prot["chain_encoding_all"].to(device)

        L = X.shape[1]
        if len(seq) != L:
            seq = seq[:L]

        esm_l30 = encoder.encode_l30(seq) if need_esm else None
        out = model(X, S, mask, ch_M, r_idx, ch_e, esm_l30=esm_l30)
        h = out["h"]
        pred = (h[mut_ids.to(device), mt_idx.to(device)] - h[mut_ids.to(device), wt_idx.to(device)]).cpu().numpy()
        y = ddg_true.numpy()

        all_preds.append(pred)
        all_tgts.append(y)
        if per_domain and len(y) >= 2 and np.std(y) > 0 and np.std(pred) > 0:
            dom_spearmans.append(float(spearmanr(pred, y).statistic))

    preds_cat = np.concatenate(all_preds)
    tgts_cat = np.concatenate(all_tgts)
    res: Dict[str, object] = {
        "dataset": ds_name,
        "n_proteins": len(dataset) - n_skipped,
        "n_skipped": n_skipped,
        "n_mutants": int(len(tgts_cat)),
        "spearman": float(spearmanr(preds_cat, tgts_cat).statistic),
        "pearson": float(pearsonr(preds_cat, tgts_cat).statistic),
        "rmse": float(np.sqrt(np.mean((preds_cat - tgts_cat) ** 2))),
        "mae": float(np.mean(np.abs(preds_cat - tgts_cat))),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if per_domain and dom_spearmans:
        arr = np.asarray(dom_spearmans, dtype=float)
        arr = arr[~np.isnan(arr)]
        res["n_domains_eval"] = int(len(arr))
        res["median_spearman"] = float(np.median(arr))
        res["mean_spearman"] = float(np.mean(arr))
    return res, preds_cat, tgts_cat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ThermoPrior across stability benchmarks and Domainome.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained ThermoPrior checkpoint (.pt).")
    parser.add_argument("--spurs_root", type=str, required=True, help="Path to SPURS repository containing external benchmark datasets.")
    parser.add_argument("--esm2_model", type=str, default=DEFAULT_ESM2_MODEL, help="HuggingFace ESM-2 model ID or local path.")
    parser.add_argument("--cache_dir", type=str, default="", help="Optional ESM-2 cache directory.")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--skip_domainome", action="store_true")
    parser.add_argument("--datasets", type=str, default="", help="Optional comma-separated subset of benchmarks to run.")
    parser.add_argument("--output_json", type=str, default="benchmark_results.json")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tail_path = os.path.join(args.cache_dir, "esm2_tail_layers25_32.pt") if args.cache_dir else None
    lm_path = os.path.join(args.cache_dir, "esm2_lm_head.pt") if args.cache_dir else None
    if tail_path and not os.path.exists(tail_path):
        tail_path = None
    if lm_path and not os.path.exists(lm_path):
        lm_path = None

    model, ckpt = load_thermoprior_checkpoint(
        checkpoint_path=args.checkpoint,
        device=device,
        esm_tail_state_or_path=tail_path,
        esm_lm_head_state_or_path=lm_path,
        esm_model_name_or_path=args.esm2_model,
        local_files_only=args.local_files_only,
    )
    need_esm = any(b in model.branches for b in SEQ_STRUCT_BRANCHES)
    encoder = (
        Esm2Encoder(device=device, model_name_or_path=args.esm2_model, local_files_only=args.local_files_only)
        if need_esm
        else None
    )

    sel_ds = {s.strip() for s in args.datasets.split(",") if s.strip()} if args.datasets else None
    results: Dict[str, object] = {}

    # 1. MegaScale test split
    megascale_dir = os.path.join(args.spurs_root, "data/dataset/megascale")
    if (sel_ds is None or "MegaScale" in sel_ds) and os.path.exists(megascale_dir):
        ms_cache = os.path.join(args.cache_dir, "megascale_test_esm2_l30.pt") if args.cache_dir else None
        ms_res = evaluate_megascale_test(model, encoder, megascale_dir, device, esm_test_cache_path=ms_cache)
        results["MegaScale"] = ms_res
        print(
            f"  MegaScale  | pooled={ms_res['overall_spearman']:.4f} "
            f"median={ms_res['median_spearman']:.4f} rmse={ms_res['rmse']:.4f} "
            f"auprc={ms_res['stab_auprc']:.4f}"
        )

    # 2. Ten external stability benchmarks + Domainome (via SPURS dataset loaders)
    _register_spurs_dataset_stubs(args.spurs_root)
    from spurs.datamodules.datasets.ddgbench import ddgBenchDataset
    from spurs.datamodules.datasets.ddggeo import ddgGeo
    from spurs.datamodules.datasets.domainome import domainome
    from spurs.datamodules.datasets.fireport import FireProtDataset

    data_root = os.path.join(args.spurs_root, "data/dataset")
    ds_specs = [
        ("S669", ddgBenchDataset(os.path.join(data_root, "S669/pdb"), os.path.join(data_root, "S669/s669_clean_dir.csv"), "S669"), False),
        ("ssym_dir", ddgBenchDataset(os.path.join(data_root, "ssym/pdb"), os.path.join(data_root, "ssym/ssym-5fold_clean_dir.csv"), "ssym_dir"), False),
        ("ssym_inv", ddgBenchDataset(os.path.join(data_root, "ssym/pdb"), os.path.join(data_root, "ssym/ssym-5fold_clean_inv.csv"), "ssym_inv"), False),
        ("fHF", FireProtDataset(split="homologue-free"), False),
        ("S461", ddgGeo(os.path.join(data_root, "geostab_data/ddG_cleaned/S461"), os.path.join(data_root, "geostab_data/ddG_cleaned/S461.csv"), "S461"), False),
        ("S783", ddgGeo(os.path.join(data_root, "geostab_data/ddG_cleaned/S783"), os.path.join(data_root, "geostab_data/ddG_cleaned/S783.csv"), "S783"), False),
        ("S2648", ddgGeo(os.path.join(data_root, "geostab_data/ddG_cleaned/S2648"), os.path.join(data_root, "geostab_data/ddG_cleaned/S2648.csv"), "S2648", stage="test"), False),
        ("S8754", ddgGeo(os.path.join(data_root, "geostab_data/ddG_cleaned/S8754"), os.path.join(data_root, "geostab_data/ddG_cleaned/S8754.csv"), "S8754"), False),
        ("S571", ddgGeo(os.path.join(data_root, "geostab_data/dTm_cleaned/S571"), os.path.join(data_root, "geostab_data/dTm_cleaned/S571.csv"), "S571"), False),
        ("S4346", ddgGeo(os.path.join(data_root, "geostab_data/dTm_cleaned/S4346"), os.path.join(data_root, "geostab_data/dTm_cleaned/S4346.csv"), "S4346"), False),
    ]
    if not args.skip_domainome and (sel_ds is None or "Domainome" in sel_ds):
        dom_pdb_dir = os.path.join(data_root, "Domainome/files_to_reproduce_analyses/analysis_files/pdb_files")
        dom_csv = os.path.join(data_root, "Domainome/Supplementary_Table_5_aPCA_vs_variant_effect_predictors.csv")
        if os.path.exists(dom_pdb_dir) and os.path.exists(dom_csv):
            ds_specs.append(("Domainome", domainome(dom_pdb_dir, dom_csv, "Domainome", stage="full"), True))

    if sel_ds is not None:
        ds_specs = [s for s in ds_specs if s[0] in sel_ds]

    raw_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    ext_spearmans: List[float] = []
    for name, ds, per_dom in ds_specs:
        res, pr, y = evaluate_spurs_dataset(model, encoder, ds, name, device, per_domain=per_dom)
        results[name] = res
        raw_preds[name] = (pr, y)
        if per_dom:
            print(
                f"  {name:10s} | domains={res.get('n_domains_eval', 0):3d} "
                f"median={res['median_spearman']:.4f} mean={res['mean_spearman']:.4f} ({res['elapsed_s']}s)"
            )
        else:
            ext_spearmans.append(float(res["spearman"]))
            print(
                f"  {name:10s} | n={res['n_mutants']:5d} sp={res['spearman']:.4f} "
                f"pr={res['pearson']:.4f} rmse={res['rmse']:.4f} mae={res['mae']:.4f} ({res['elapsed_s']}s)"
            )

    if len(ext_spearmans) == 10:
        results["external_mean_spearman"] = float(np.mean(ext_spearmans))
        print(f"  External mean Spearman (10 benchmarks): {results['external_mean_spearman']:.4f}")

    if "ssym_dir" in raw_preds and "ssym_inv" in raw_preds:
        p_dir = raw_preds["ssym_dir"][0]
        p_inv = raw_preds["ssym_inv"][0]
        if len(p_dir) == len(p_inv):
            anti = {
                "n_pairs": int(len(p_dir)),
                "r_dir_inv": float(pearsonr(p_dir, p_inv).statistic),
                "mean_delta": float(np.mean(p_dir + p_inv)),
                "mean_abs_delta": float(np.mean(np.abs(p_dir + p_inv))),
            }
            results["ssym_antisym"] = anti
            print(
                f"  Ssym antisymmetry (n={anti['n_pairs']}): "
                f"r_dir_inv={anti['r_dir_inv']:.4f}, mean_|delta|={anti['mean_abs_delta']:.4f} kcal/mol"
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(
            {"checkpoint": args.checkpoint, "epoch": ckpt.get("epoch"), "results": results},
            f,
            indent=2,
        )
    print(f"\nSaved benchmark evaluation results -> {args.output_json}")


if __name__ == "__main__":
    main()
