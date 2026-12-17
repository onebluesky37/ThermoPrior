#!/usr/bin/env bash
# Reproducibility script for ThermoPrior (main model, 3-seed runs, ablations,
# single-branch controls, and matched 6-branch SPURS-style ensemble control).
#
# Usage:
#   export MEGASCALE_DIR="/path/to/SPURS/data/dataset/megascale"
#   export MPNN_DIR="/path/to/ProteinMPNN/vanilla_model_weights"
#   export CACHE_DIR="cache/esm2"
#   export OUTPUT_DIR="outputs"
#   bash scripts/run_reproduce.sh

set -euo pipefail

MEGASCALE_DIR="${MEGASCALE_DIR:?Please set MEGASCALE_DIR}"
MPNN_DIR="${MPNN_DIR:?Please set MPNN_DIR}"
CACHE_DIR="${CACHE_DIR:-cache/esm2}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
ESM2_MODEL="${ESM2_MODEL:-facebook/esm2_t33_650M_UR50D}"

COMMON_ARGS=(
  --megascale_dir "${MEGASCALE_DIR}"
  --mpnn_dir "${MPNN_DIR}"
  --cache_dir "${CACHE_DIR}"
  --output_dir "${OUTPUT_DIR}"
  --epochs 85
  --patience 25
  --lr 1e-4
  --mpnn_lr 1e-4
  --weight_decay 2e-3
  --head_hidden 512
  --head_dropout 0.15
  --lambda_ens 0.50
  --lambda_corr 0.30
  --lambda_pair 0.15
  --lambda_site 0.20
  --lambda_anc 0.01
)

# 0. Prepare frozen ESM-2 components and MegaScale L30 caches
if [ ! -f "${CACHE_DIR}/esm2_lm_head.pt" ] || [ ! -f "${CACHE_DIR}/megascale_train_esm2_l30.pt" ]; then
  python scripts/prepare_esm2_cache.py \
    --esm2_model "${ESM2_MODEL}" \
    --cache_dir "${CACHE_DIR}" \
    --megascale_dir "${MEGASCALE_DIR}"
fi

# 1. Main ThermoPrior model (reference seed 45 + reproducibility seeds 42 and 43)
for SEED in 45 42 43; do
  python scripts/train.py \
    --exp_name "thermoprior_seed${SEED}" \
    --seed "${SEED}" \
    "${COMMON_ARGS[@]}"
done

# 2. Component ablations (seed 45)
python scripts/train.py --exp_name "abl_no_prior" --seed 45 --no_prior "${COMMON_ARGS[@]}"
python scripts/train.py --exp_name "abl_no_structural_stream" --seed 45 --branches "evo,blind,blind_030" "${COMMON_ARGS[@]}"
python scripts/train.py --exp_name "abl_uniform_noise_020" --seed 45 --uniform_mpnn_020 "${COMMON_ARGS[@]}"

# 3. Single-branch models (seed 45)
python scripts/train.py --exp_name "single_seqstruct_context" --seed 45 --branches "blind" "${COMMON_ARGS[@]}"
python scripts/train.py --exp_name "single_seqstruct_wt" --seed 45 --branches "evo" "${COMMON_ARGS[@]}"
python scripts/train.py --exp_name "single_struct_only" --seed 45 --branches "struct" "${COMMON_ARGS[@]}"

# 4. Matched six-branch SPURS-style ensemble control (seed 45)
python scripts/train.py \
  --exp_name "ctrl_spurs_6branch" \
  --seed 45 \
  --branches "evo_r1,evo_r2,evo_r3,evo_r4,evo_r5,evo_r6" \
  --no_prior \
  --uniform_mpnn_020 \
  "${COMMON_ARGS[@]}"
