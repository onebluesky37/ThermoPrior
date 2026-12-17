# ThermoPrior: Transferring Pretrained Amino Acid Preferences for Generalizable Protein Stability Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official PyTorch implementation of **ThermoPrior**, a prior-guided residual learning framework for single-pass prediction of protein single-point mutation stability changes (ΔΔG, kcal/mol; negative values indicate stabilization).

## Overview

ThermoPrior adopts a two-stage architecture to score all 19*L* single substitutions of a protein of length *L* in a single forward pass:

1. **Complementary Dual-Stream Encoder (CDSE)**: Combines a three-branch *Sequence–Structure Stream* (`SeqStruct-WT` at 0.20 Å and two target-masked `SeqStruct-Context` branches at 0.20 Å and 0.30 Å, fusing trainable ProteinMPNN features into frozen ESM-2 650M) with a three-branch PLM-free *Structural Stream* (`Struct-Only` at 0.10 Å, 0.20 Å, and 0.30 Å, augmented with 38-dimensional local backbone geometric descriptors).
2. **Boltzmann-Prior Residual Field (BPRF)**: Explicitly retains relative amino acid preferences from frozen pretrained ESM-2 and ProteinMPNN output heads as zero-sum centered priors, and learns supervised stability-specific residual corrections in the same zero-mean subspace. Equal-weight averaging across all six branches yields a site-wise potential matrix *h* ∈ ℝ<sup>*L*×20</sup>, scoring every single substitution via state differences:

$$\widehat{\Delta\Delta G}(i, w \to m) = h_{i,m} - h_{i,w}$$

## Repository Structure

```text
ThermoPrior/
├── thermoprior/
│   ├── __init__.py            # Public API exports
│   ├── model.py               # CDSE + BPRF (ThermoPriorModel) & checkpoint loader
│   ├── mpnn_core.py           # ProteinMPNN encoder/decoder backbone
│   ├── geometry.py            # 38-dimensional local backbone geometric descriptors
│   ├── esm_utils.py           # ESM-2 650M layer-30 encoder, frozen tail & LM head
│   ├── losses.py              # Composite field loss (MSE, Pearson, pairwise, site)
│   ├── pdb_utils.py           # Standalone PDB single-chain backbone parser
│   └── data_utils.py          # MegaScale split loader and evaluation metrics
├── scripts/
│   ├── predict.py             # Single-pass ΔΔG prediction from any wild-type PDB
│   ├── prepare_esm2_cache.py  # Extract frozen ESM-2 tail/LM head & cache MegaScale L30
│   ├── train.py               # Train ThermoPrior, ablations, or ensemble controls
│   ├── evaluate_benchmarks.py # Evaluate MegaScale, 10 external sets, Ssym & Domainome
│   ├── evaluate_downstream.py # Functional site, ClinVar & paired statistical tests
│   └── run_reproduce.sh       # End-to-end paper reproduction script
├── configs/
│   └── thermoprior_default.json
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.10+ and a CUDA-capable GPU are recommended.

```bash
git clone https://github.com/jczhongcs/ThermoPrior.git
cd ThermoPrior
conda create -n thermoprior python=3.10 -y
conda activate thermoprior
pip install -r requirements.txt
```

## Pretrained Backbones and Datasets

1. **ESM-2 650M**: Downloaded automatically via HuggingFace (`facebook/esm2_t33_650M_UR50D`), or specify a local directory with `--esm2_model /path/to/esm2_t33_650M_UR50D --local_files_only`.
2. **ProteinMPNN Weights** (required for training from scratch): Download `v_48_010.pt`, `v_48_020.pt`, and `v_48_030.pt` from the official [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) repository (`vanilla_model_weights/`).
3. **Training & Benchmark Datasets**: MegaScale (<25% MMseqs2 homology-controlled split), the ten external stability benchmarks (Ssym direct/inverse, S2648, S783, FireProt-HF, S461, S8754, S669, S4346, S571), and Domainome follow the official [SPURS](https://github.com/luo-group/SPURS) benchmark setup.

## Quick Start: Single-Pass PDB Prediction

Score all 19*L* single-point mutations for any wild-type PDB file in one forward pass:

```bash
python scripts/predict.py \
  --pdb example.pdb \
  --chain A \
  --checkpoint checkpoints/thermoprior.pt \
  --output_csv predictions.csv \
  --top_k 10
```

Optional arguments:
- `--mutations A12V,G45D`: filter output CSV to specific 1-indexed mutations.
- `--save_matrix ddg_matrix.npy`: save the raw [*L*, 20] predicted ΔΔG matrix (`ACDEFGHIKLMNPQRSTVWY` column order).
- `--cache_dir cache/esm2`: reuse pre-extracted `esm2_tail_layers25_32.pt` and `esm2_lm_head.pt` for faster startup.

## Training from Scratch

### 1. Prepare Frozen ESM-2 Components and MegaScale L30 Cache

```bash
python scripts/prepare_esm2_cache.py \
  --esm2_model facebook/esm2_t33_650M_UR50D \
  --cache_dir cache/esm2 \
  --megascale_dir /path/to/SPURS/data/dataset/megascale
```

### 2. Train ThermoPrior

```bash
python scripts/train.py \
  --exp_name thermoprior \
  --megascale_dir /path/to/SPURS/data/dataset/megascale \
  --mpnn_dir /path/to/ProteinMPNN/vanilla_model_weights \
  --cache_dir cache/esm2 \
  --output_dir outputs
```

### 3. Reproduce Full Paper Suite (Multiple Runs, Ablations, Single-Branch & 6-Branch Control)

```bash
export MEGASCALE_DIR=/path/to/SPURS/data/dataset/megascale
export MPNN_DIR=/path/to/ProteinMPNN/vanilla_model_weights
bash scripts/run_reproduce.sh
```

## Benchmark Evaluation

Evaluate MegaScale, all ten external stability benchmarks, Ssym cross-structure antisymmetry, and Domainome:

```bash
python scripts/evaluate_benchmarks.py \
  --checkpoint outputs/thermoprior/best.pt \
  --spurs_root /path/to/SPURS \
  --cache_dir cache/esm2 \
  --output_json outputs/thermoprior/benchmark_results.json
```

## Summary of Main Results

### Overall Stability Prediction and Generalization

| Method | MegaScale Pooled ρ ↑ | MegaScale Median ρ ↑ | Natural Median ρ ↑ | *De novo* Median ρ ↑ | External Mean (10 sets) ↑ | Domainome Median ρ ↑ | Ssym \|δ\| (kcal/mol) ↓ | Stabilizing AUPRC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ESM-2 | 0.277 | 0.453 | 0.527 | 0.175 | 0.303 | 0.258 | N/A | 0.053 |
| ProteinMPNN | 0.517 | 0.615 | 0.652 | 0.419 | 0.479 | 0.402 | N/A | 0.087 |
| ThermoMPNN | 0.720 | 0.765 | 0.798 | 0.750 | 0.591 | 0.525 | 0.705 | 0.188 |
| SPURS | 0.741 | 0.827 | 0.841 | 0.766 | 0.638 | 0.540 | 0.458 | 0.245 |
| **ThermoPrior** | **0.772** | **0.839** | **0.868** | **0.815** | **0.655** | **0.574** | **0.330** | **0.258** |

- ThermoPrior outperforms SPURS on **27/28** MegaScale test domains, **all 11** stability benchmarks, **466/522** human protein domains in Domainome, and lowers Ssym cross-structure antisymmetry error by **27.9%** (lower error on 263/342 mutation pairs).

### Matched Ensemble Comparison and Component Ablations

| Model / Removed Component | Pooled ρ ↑ | Domain ρ ↑ | *De novo* ρ ↑ | External ρ ↑ | Human ρ ↑ | Ssym \|δ\| (kcal/mol) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SPURS | 0.741 | 0.827 | 0.766 | 0.638 | 0.540 | 0.458 |
| Direct-regression ensemble (6-branch) | 0.768 | 0.832 | 0.806 | 0.637 | 0.559 | 0.553 |
| **ThermoPrior** | **0.772** | **0.839** | **0.815** | **0.655** | **0.574** | **0.330** |
| Δ vs. direct-regression ensemble | +0.004 | +0.008 | +0.010 | +0.018 | +0.015 | **−40.3%** |
| *w/o Pretrained priors* (Δ) | −0.007 | **−0.017** | **−0.012** | **−0.012** | **−0.014** | **+0.072** |
| *w/o Structural stream* (Δ) | **−0.010** | −0.002 | −0.006 | −0.008 | −0.001 | +0.046 |
| *Uniform noise (0.20 Å)* (Δ) | −0.004 | −0.006 | −0.009 | −0.006 | −0.005 | +0.014 |

### Downstream Biological Applications

- **Functional site identification** (255 human domains): mean AUROC **0.685** (vs. 0.684 for SPURS).
- **ProteinGym fitness prediction** (143 DMS assays): zero-shot mean Spearman ρ **0.390** (vs. 0.369 for SPURS; wins on 103/143 assays), with consistent gains across low-*N* supervised regimes (*N* = 48–240).
- **ClinVar pathogenicity** (866 missense variants across 183 proteins): AUROC **0.695** from predicted ΔΔG alone (vs. 0.685 for SPURS) and **0.705** when combined with residue buriedness.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
