#!/bin/bash
#SBATCH --job-name=split_es_pt_zero_flow
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=04:00:00

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}

PYTHON=${PYTHON:-python3.11}
SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-12}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK}}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-${SLURM_CPUS_PER_TASK}}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-${SLURM_CPUS_PER_TASK}}

SCRIPT=${PROJECT_DIR}/scripts/split_region_zero_flow_refactored.py

NODES=${NODES:-${PROJECT_DIR}/states/pantagruel_hybrid_continental/base_dispatch/nodes.csv}
LINES=${LINES:-${PROJECT_DIR}/states/pantagruel_hybrid_continental/base_dispatch/lines.csv}
OUTPUT_DIR=${OUTPUT_DIR:-${PROJECT_DIR}/states/pantagruel_hybrid_continental/splits/lt_ee_lv_zero_flow_v1}

echo "[INFO] project: ${PROJECT_DIR}"
echo "[INFO] nodes:   ${NODES}"
echo "[INFO] lines:   ${LINES}"
echo "[INFO] output:  ${OUTPUT_DIR}"

"${PYTHON}" "${SCRIPT}" \
    --nodes-csv "${NODES}" \
    --lines-csv "${LINES}" \
    --output-dir "${OUTPUT_DIR}" \
    --region-countries LT EE LV\
    --control-mode interface \
    --max-outer-iterations 8 \
    --alpha 1.0 \
    --ridge 1e-10 \
    --flow-tol 1e-5 \
    --region-power-tol 1e-5 \
    --newton-max-iter 80 \
    --newton-tol 1e-6 \
    "$@"
