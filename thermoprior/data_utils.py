"""MegaScale dataset loader and stability evaluation metrics."""

import json
import os
import pickle
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from .pdb_utils import AA_TO_IDX


def featurize_parsed_pdb(pdb_entry: dict, wt_seq: str) -> Dict[str, torch.Tensor]:
    """Convert a parsed MegaScale JSON entry into ProteinMPNN input tensors."""
    chainid = None
    for k in pdb_entry.keys():
        if k.startswith("seq_chain_"):
            chainid = k.split("_")[-1]
            break
    assert chainid is not None, f"No seq_chain_* key found in PDB entry {pdb_entry.get('name')}"
    coords_dict = pdb_entry[f"coords_chain_{chainid}"]
    x_chain = np.stack(
        [
            coords_dict[f"N_chain_{chainid}"],
            coords_dict[f"CA_chain_{chainid}"],
            coords_dict[f"C_chain_{chainid}"],
            coords_dict[f"O_chain_{chainid}"],
        ],
        axis=1,
    ).astype(np.float32)
    L = len(wt_seq)
    assert x_chain.shape[0] == L, f"Length mismatch: coords {x_chain.shape[0]} vs seq {L}"

    isnan = np.isnan(x_chain)
    mask = np.isfinite(np.sum(x_chain, axis=(1, 2))).astype(np.float32)
    x_chain = x_chain.copy()
    x_chain[isnan] = 0.0

    S = np.array([AA_TO_IDX.get(a, 20) for a in wt_seq], dtype=np.int64)
    residue_idx = np.arange(L, dtype=np.int64)
    chain_M = np.ones(L, dtype=np.float32)
    chain_encoding_all = np.ones(L, dtype=np.int64)

    return {
        "X": torch.from_numpy(x_chain).unsqueeze(0),
        "S": torch.from_numpy(S).unsqueeze(0),
        "mask": torch.from_numpy(mask).unsqueeze(0),
        "chain_M": torch.from_numpy(chain_M).unsqueeze(0),
        "residue_idx": torch.from_numpy(residue_idx).unsqueeze(0),
        "chain_encoding_all": torch.from_numpy(chain_encoding_all).unsqueeze(0),
    }


def load_megascale_domains(
    megascale_dir: str,
    split: str = "train",
) -> List[Dict]:
    """Load SPURS MegaScale single-mutation train/val/test splits (<25% MMseqs2 identity).

    Sign convention: ``ddG = -float(ddG_ML)``, so negative values indicate stabilization.
    """
    csv_path = os.path.join(megascale_dir, "Tsuboyama2023_Dataset2_Dataset3_20230416.csv")
    df_raw = pd.read_csv(csv_path, usecols=["ddG_ML", "mut_type", "WT_name", "aa_seq", "dG_ML"])
    df_raw = df_raw.loc[df_raw.ddG_ML != "-", :].reset_index(drop=True)

    df_single = df_raw.loc[
        ~df_raw.mut_type.str.contains("ins")
        & ~df_raw.mut_type.str.contains("del")
        & ~df_raw.mut_type.str.contains(":"),
        :,
    ].reset_index(drop=True)

    if split != "test":
        mmseq_path = os.path.join(megascale_dir, "mmseq_mut_search_0.25.m8")
        drop_idx = set()
        with open(mmseq_path, "r", encoding="utf-8") as f:
            for line in f:
                drop_idx.add(int(line.split("\t")[1]))
        df_single = df_single.loc[~df_single.index.isin(drop_idx), :].reset_index(drop=True)

    with open(os.path.join(megascale_dir, "mega_splits.pkl"), "rb") as f:
        splits = pickle.load(f)
    split_wt_names = list(splits[split])

    with open(os.path.join(megascale_dir, "parsed_structure.json"), "r", encoding="utf-8") as f:
        parsed_pdbs = json.load(f)

    single_groups = {k: g for k, g in df_single.groupby("WT_name")}

    domains = []
    for wt_name in split_wt_names:
        if wt_name not in single_groups:
            continue
        grp = single_groups[wt_name]
        wt_rows = grp.loc[grp.mut_type == "wt"]
        mut_rows = grp.loc[grp.mut_type != "wt"]
        if len(wt_rows) == 0 or len(mut_rows) == 0:
            continue

        wt_seq = str(wt_rows.iloc[0]["aa_seq"])
        pdb_key = wt_name.split(".pdb")[0].replace("|", ":")
        if pdb_key not in parsed_pdbs:
            continue
        pdb_entry = parsed_pdbs[pdb_key]
        if pdb_entry.get("seq", "") != wt_seq:
            continue

        feats = featurize_parsed_pdb(pdb_entry, wt_seq)
        s_pos, s_wt, s_mt, s_ddg = [], [], [], []
        for row in mut_rows.itertuples(index=False):
            mt_str = row.mut_type
            if len(row.aa_seq) != len(wt_seq):
                continue
            wt_aa = mt_str[0]
            mt_aa = mt_str[-1]
            pos = int(mt_str[1:-1]) - 1
            if wt_seq[pos] != wt_aa or row.aa_seq[pos] != mt_aa:
                continue
            if wt_aa not in AA_TO_IDX or mt_aa not in AA_TO_IDX:
                continue
            s_pos.append(pos)
            s_wt.append(AA_TO_IDX[wt_aa])
            s_mt.append(AA_TO_IDX[mt_aa])
            s_ddg.append(-float(row.ddG_ML))

        if len(s_pos) == 0:
            continue

        domains.append(
            {
                "wt_name": wt_name,
                "pdb_key": pdb_key,
                "wt_seq": wt_seq,
                **feats,
                "single_pos": torch.tensor(s_pos, dtype=torch.long),
                "single_wt": torch.tensor(s_wt, dtype=torch.long),
                "single_mt": torch.tensor(s_mt, dtype=torch.long),
                "single_ddG": torch.tensor(s_ddg, dtype=torch.float32),
            }
        )
    return domains


def compute_megascale_metrics(
    preds_by_domain: Dict[str, np.ndarray],
    targets_by_domain: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Compute pooled/per-domain Spearman & Pearson correlations, RMSE/MAE, and stabilizing AUPRC."""
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score

    per_srho, per_prho = [], []
    all_preds, all_targets = [], []
    for name in sorted(preds_by_domain.keys()):
        p = preds_by_domain[name]
        y = targets_by_domain[name]
        if len(y) < 2:
            continue
        sr = spearmanr(p, y)[0]
        pr = pearsonr(p, y)[0]
        if not np.isnan(sr):
            per_srho.append(sr)
        if not np.isnan(pr):
            per_prho.append(pr)
        all_preds.append(p)
        all_targets.append(y)

    all_p = np.concatenate(all_preds)
    all_y = np.concatenate(all_targets)
    rmse = float(np.sqrt(np.mean((all_p - all_y) ** 2)))
    mae = float(np.mean(np.abs(all_p - all_y)))

    stab_true = (all_y < -0.5).astype(np.int32)
    stab_score = -all_p
    stab_auprc = float(average_precision_score(stab_true, stab_score))
    stab_auroc = float(roc_auc_score(stab_true, stab_score))

    return {
        "n_domains": len(per_srho),
        "n_mutants": int(len(all_y)),
        "median_spearman": float(np.median(per_srho)),
        "mean_spearman": float(np.mean(per_srho)),
        "median_pearson": float(np.median(per_prho)),
        "overall_spearman": float(spearmanr(all_p, all_y)[0]),
        "overall_pearson": float(pearsonr(all_p, all_y)[0]),
        "rmse": rmse,
        "mae": mae,
        "stab_n_pos": int(stab_true.sum()),
        "stab_auprc": stab_auprc,
        "stab_auroc": stab_auroc,
    }
