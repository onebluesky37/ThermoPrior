#!/usr/bin/env python3
"""Downstream biological evaluations for ThermoPrior:
  1. Functional site identification across 255 NCBI CDD-annotated human domains.
  2. ClinVar missense pathogenicity prediction across 183 proteins.
  3. Paired Wilcoxon signed-rank and 10,000-resample paired bootstrap testing.
"""

import argparse
import json
import os
import pickle
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score


def normalize_ddg_for_func(ddg: np.ndarray) -> np.ndarray:
    """Invert and quantile-normalize ddG to [0, 1] stability scores (higher = more stable)."""
    s = -ddg
    lo, hi = np.nanpercentile(s, 0.1), np.nanpercentile(s, 99.9)
    return np.clip((s - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def fit_weighted_sigmoid_residuals(esm1v: np.ndarray, s_stab: np.ndarray) -> np.ndarray:
    """Fit weighted sigmoid mapping ESM-1v evolutionary scores to stability and return residuals."""
    valid = np.isfinite(esm1v) & np.isfinite(s_stab)
    X = esm1v[valid]
    y = s_stab[valid]
    w = np.clip(y + 0.1, 0.1, 2.0)

    def _sigmoid(x, xmid, scal):
        z = np.clip(-(x - xmid) / scal, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(z))

    def _loss(params):
        xmid, scal = params
        pred = _sigmoid(X, xmid, scal)
        return float(np.sum((w ** 2) * ((y - pred) ** 2)))

    x0 = [float(np.clip(np.median(X), -19.0, -5.5)), 1.5]
    res = minimize(_loss, x0, bounds=[(-20.0, -5.0), (0.2, float(np.e))], method="L-BFGS-B")
    xmid, scal = res.x
    return s_stab - _sigmoid(esm1v, xmid, scal)


def evaluate_functional_sites(
    domainome_df: pd.DataFrame,
    ddg_preds: np.ndarray,
    cdd_annotations: Dict,
    esm_col: str = "esm1v_score_domain",
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, object]:
    """Evaluate functional site identification AUROC and 95% domain-level bootstrap CI."""
    s_stab = normalize_ddg_for_func(ddg_preds)
    esm1v = domainome_df[esm_col].values.astype(np.float64)
    resid = fit_weighted_sigmoid_residuals(esm1v, s_stab)

    work = domainome_df[["domain_ID", "uniprot_ID", "upos"]].copy()
    work["resid"] = resid

    aurocs = []
    func_scores, nonfunc_scores = [], []
    for dom_id, grp in work.groupby("domain_ID", sort=False):
        uid = str(grp["uniprot_ID"].iloc[0])
        ann = cdd_annotations.get(uid)
        if not ann:
            continue
        func_pos = set()
        for v in ann.values():
            if isinstance(v, (list, set, tuple)):
                func_pos.update(int(p) for p in v)
        site_df = grp.groupby("upos", sort=False)["resid"].mean().reset_index()
        labels = np.array([1 if int(u) in func_pos else 0 for u in site_df["upos"].values], dtype=np.int32)
        if labels.sum() == 0 or labels.sum() == len(labels):
            continue
        scores = site_df["resid"].values.astype(np.float64)
        valid = np.isfinite(scores)
        if labels[valid].sum() == 0 or labels[valid].sum() == valid.sum():
            continue
        aurocs.append(float(roc_auc_score(labels[valid], scores[valid])))
        func_scores.append(scores[valid & (labels == 1)])
        nonfunc_scores.append(scores[valid & (labels == 0)])

    aurocs_arr = np.asarray(aurocs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(aurocs_arr), size=(n_boot, len(aurocs_arr)))
    boot_means = aurocs_arr[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    f_all = np.concatenate(func_scores)
    nf_all = np.concatenate(nonfunc_scores)
    mw_p = float(mannwhitneyu(f_all, nf_all, alternative="greater").pvalue)

    return {
        "n_domains": int(len(aurocs_arr)),
        "mean_auroc": float(aurocs_arr.mean()),
        "median_auroc": float(np.median(aurocs_arr)),
        "ci95": [float(ci_lo), float(ci_hi)],
        "mannwhitney_p": mw_p,
    }


def evaluate_clinvar_pathogenicity(
    ddg: np.ndarray,
    rsasa: np.ndarray,
    y_bin: np.ndarray,
) -> Dict[str, object]:
    """Evaluate ClinVar missense pathogenicity prediction directly from ddG and buriedness sweep."""
    lo, hi = np.nanpercentile(ddg, 0.1), np.nanpercentile(ddg, 99.9)
    ddg_n = np.clip((ddg - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    buried_n = 1.0 - np.clip(rsasa / 100.0, 0.0, 1.0)

    alpha_aucs = {}
    for k in range(11):
        a = round(0.1 * k, 1)
        score = a * ddg_n + (1.0 - a) * buried_n
        alpha_aucs[f"{a:.1f}"] = float(roc_auc_score(y_bin, score))

    best_a = max(alpha_aucs, key=lambda k: alpha_aucs[k])
    buried_m = rsasa < 20.0
    exposed_m = ~buried_m
    path_ddg = ddg[y_bin == 1]
    ben_ddg = ddg[y_bin == 0]

    return {
        "n_variants": int(len(y_bin)),
        "n_pathogenic": int((y_bin == 1).sum()),
        "n_benign": int((y_bin == 0).sum()),
        "auroc_ddg_only": alpha_aucs["1.0"],
        "auroc_best": alpha_aucs[best_a],
        "best_alpha": float(best_a),
        "auprc_ddg_only": float(average_precision_score(y_bin, ddg)),
        "alpha_curve": alpha_aucs,
        "mean_ddg_diff_all": float(path_ddg.mean() - ben_ddg.mean()),
        "mean_ddg_diff_buried": float(ddg[(y_bin == 1) & buried_m].mean() - ddg[(y_bin == 0) & buried_m].mean()),
        "mean_ddg_diff_exposed": float(ddg[(y_bin == 1) & exposed_m].mean() - ddg[(y_bin == 0) & exposed_m].mean()),
        "mannwhitney_p": float(mannwhitneyu(path_ddg, ben_ddg, alternative="greater").pvalue),
    }


def paired_wilcoxon_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    stat: str = "median",
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute paired two-sided Wilcoxon signed-rank test and 10,000-resample paired bootstrap 95% CI."""
    stat_fn = np.median if stat == "median" else np.mean
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boots = np.array([stat_fn(a[i]) - stat_fn(b[i]) for i in idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    _, p_w = wilcoxon(a, b, alternative="two-sided")

    return {
        "n": int(len(a)),
        "model_a": float(stat_fn(a)),
        "model_b": float(stat_fn(b)),
        "delta": float(stat_fn(a) - stat_fn(b)),
        "ci95": [float(lo), float(hi)],
        "wilcoxon_p": float(p_w),
        "a_higher": int((a > b).sum()),
        "b_higher": int((b > a).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description="Run functional-site evaluation from Domainome ddG predictions.")
    parser.add_argument("--domainome_csv", type=str, required=True, help="Path to Domainome Supplementary Table 5 CSV.")
    parser.add_argument("--preds_npy", type=str, required=True, help="Path to saved Domainome predicted ddG (.npy).")
    parser.add_argument("--cdd_pkl", type=str, required=True, help="Path to NCBI CDD functional site annotation pickle.")
    parser.add_argument("--output_json", type=str, default="functional_site_results.json")
    args = parser.parse_args()

    df = pd.read_csv(args.domainome_csv)
    preds = np.load(args.preds_npy)
    with open(args.cdd_pkl, "rb") as f:
        cdd = pickle.load(f)

    res = evaluate_functional_sites(df, preds, cdd)
    print(json.dumps(res, indent=2))
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
