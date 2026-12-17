#!/usr/bin/env python3
"""Prepare frozen ESM-2 650M upper layers, 20-AA LM head, and optional MegaScale L30 caches."""

import argparse
import os
import sys
import time

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from thermoprior.data_utils import load_megascale_domains
from thermoprior.esm_utils import DEFAULT_ESM2_MODEL, Esm2Encoder, extract_esm2_components


def main():
    parser = argparse.ArgumentParser(description="Extract frozen ESM-2 components and cache MegaScale L30 features.")
    parser.add_argument("--esm2_model", type=str, default=DEFAULT_ESM2_MODEL, help="HuggingFace model ID or local path.")
    parser.add_argument("--local_files_only", action="store_true", help="Load ESM-2 strictly from local files.")
    parser.add_argument("--cache_dir", type=str, default="cache/esm2", help="Directory to store extracted weights and caches.")
    parser.add_argument(
        "--megascale_dir",
        type=str,
        default="",
        help="Path to MegaScale dataset directory (skip MegaScale L30 caching if omitted).",
    )
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for ESM-2 encoding.")
    args = parser.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    print(f"Extracting frozen ESM-2 layers 25-32 and 20-AA LM head from: {args.esm2_model}")
    tail_state, lm_head_state = extract_esm2_components(
        args.esm2_model, local_files_only=args.local_files_only
    )
    tail_path = os.path.join(args.cache_dir, "esm2_tail_layers25_32.pt")
    lm_path = os.path.join(args.cache_dir, "esm2_lm_head.pt")
    torch.save(tail_state, tail_path)
    torch.save(lm_head_state, lm_path)
    print(f"Saved frozen ESM-2 tail -> {tail_path}")
    print(f"Saved frozen ESM-2 LM head -> {lm_path} ({time.time() - t0:.1f}s)")

    if not args.megascale_dir:
        print("No --megascale_dir provided; skipping MegaScale L30 embedding cache.")
        return

    encoder = Esm2Encoder(
        device=device,
        model_name_or_path=args.esm2_model,
        local_files_only=args.local_files_only,
    )
    for split in ("train", "val", "test"):
        t1 = time.time()
        domains = load_megascale_domains(args.megascale_dir, split=split)
        wt_seqs = [d["wt_seq"] for d in domains]
        wt_keys = [d["wt_name"] for d in domains]
        wt_embeds = encoder.encode_batch_l30(wt_seqs, batch_size=args.batch_size)
        cache = {"wt_embeds": {k: e for k, e in zip(wt_keys, wt_embeds)}}
        out_path = os.path.join(args.cache_dir, f"megascale_{split}_esm2_l30.pt")
        torch.save(cache, out_path)
        print(f"Cached MegaScale {split:5s} ({len(domains)} domains) -> {out_path} ({time.time() - t1:.1f}s)")


if __name__ == "__main__":
    main()
