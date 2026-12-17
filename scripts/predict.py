#!/usr/bin/env python3
"""Single-pass stability prediction for all 19L single-point mutations of a PDB protein."""

import argparse
import csv
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from thermoprior.esm_utils import DEFAULT_ESM2_MODEL, Esm2Encoder
from thermoprior.model import SEQ_STRUCT_BRANCHES, load_thermoprior_checkpoint
from thermoprior.pdb_utils import AA20, parse_pdb_chain


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict single-mutation stability changes (ddG, kcal/mol; negative = stabilizing) from a PDB file."
    )
    parser.add_argument("--pdb", type=str, required=True, help="Path to input wild-type PDB file.")
    parser.add_argument("--chain", type=str, default=None, help="Chain ID to score (defaults to first chain in PDB).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained ThermoPrior checkpoint (.pt).")
    parser.add_argument("--output_csv", type=str, default="predictions.csv", help="Output CSV path.")
    parser.add_argument("--save_matrix", type=str, default="", help="Optional path to save raw [L, 20] ddG numpy matrix (.npy).")
    parser.add_argument("--esm2_model", type=str, default=DEFAULT_ESM2_MODEL, help="HuggingFace ESM-2 model ID or local path.")
    parser.add_argument("--cache_dir", type=str, default="", help="Optional cache directory containing esm2_tail_layers25_32.pt and esm2_lm_head.pt.")
    parser.add_argument("--local_files_only", action="store_true", help="Load ESM-2 strictly from local files.")
    parser.add_argument("--mutations", type=str, default="", help="Optional comma-separated mutations (1-indexed, e.g., A12V,G45D) to filter output.")
    parser.add_argument("--top_k", type=int, default=10, help="Print top-K most stabilizing predicted mutations.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)

    tail_path = os.path.join(args.cache_dir, "esm2_tail_layers25_32.pt") if args.cache_dir else None
    lm_path = os.path.join(args.cache_dir, "esm2_lm_head.pt") if args.cache_dir else None
    if tail_path and not os.path.exists(tail_path):
        tail_path = None
    if lm_path and not os.path.exists(lm_path):
        lm_path = None

    print(f"Loading ThermoPrior checkpoint: {args.checkpoint}")
    model, _ = load_thermoprior_checkpoint(
        checkpoint_path=args.checkpoint,
        device=device,
        esm_tail_state_or_path=tail_path,
        esm_lm_head_state_or_path=lm_path,
        esm_model_name_or_path=args.esm2_model,
        local_files_only=args.local_files_only,
    )

    parsed = parse_pdb_chain(args.pdb, chain=args.chain)
    seq = parsed["seq"]
    resnums = parsed["resnums"]
    L = len(seq)
    print(f"Parsed {args.pdb} (chain {parsed['chain']}, length {L})")

    need_esm = any(b in model.branches for b in SEQ_STRUCT_BRANCHES)
    esm_l30 = None
    if need_esm:
        encoder = Esm2Encoder(
            device=device,
            model_name_or_path=args.esm2_model,
            local_files_only=args.local_files_only,
        )
        esm_l30 = encoder.encode_l30(seq)

    X = parsed["X"].to(device)
    S = parsed["S"].to(device)
    mask = parsed["mask"].to(device)
    ch_M = parsed["chain_M"].to(device)
    r_idx = parsed["residue_idx"].to(device)
    ch_e = parsed["chain_encoding_all"].to(device)

    out = model(X, S, mask, ch_M, r_idx, ch_e, esm_l30=esm_l30)
    ddg_mat = model.predict_ddg_matrix(out["h"], S[0]).cpu().numpy()  # [L, 20]

    if args.save_matrix:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_matrix)), exist_ok=True)
        np.save(args.save_matrix, ddg_mat)
        print(f"Saved [L={L}, 20] ddG matrix -> {args.save_matrix}")

    filter_set = None
    if args.mutations.strip():
        filter_set = {m.strip() for m in args.mutations.split(",") if m.strip()}

    rows = []
    for i, wt_aa in enumerate(seq):
        if wt_aa not in AA20:
            continue
        for j, mt_aa in enumerate(AA20):
            if mt_aa == wt_aa:
                continue
            mut_seq_idx = f"{wt_aa}{i + 1}{mt_aa}"
            mut_pdb_idx = f"{wt_aa}{resnums[i]}{mt_aa}"
            if filter_set is not None and (mut_seq_idx not in filter_set and mut_pdb_idx not in filter_set):
                continue
            rows.append({
                "mutation": mut_seq_idx,
                "pdb_mutation": mut_pdb_idx,
                "position_1idx": i + 1,
                "pdb_resnum": resnums[i],
                "wt": wt_aa,
                "mt": mt_aa,
                "pred_ddG": float(ddg_mat[i, j]),
            })

    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["mutation", "pdb_mutation", "position_1idx", "pdb_resnum", "wt", "mt", "pred_ddG"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} single-mutation predictions -> {args.output_csv}")

    if args.top_k > 0 and rows:
        top_rows = sorted(rows, key=lambda r: r["pred_ddG"])[: args.top_k]
        print(f"\nTop {len(top_rows)} predicted stabilizing substitutions (most negative ddG, kcal/mol):")
        for r in top_rows:
            print(f"  {r['mutation']:8s} (PDB {r['pdb_mutation']:8s}): {r['pred_ddG']:+.4f} kcal/mol")


if __name__ == "__main__":
    main()
