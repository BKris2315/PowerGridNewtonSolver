#!/bin/bash
#SBATCH --job-name=bif_bij_fine_v1
#SBATCH --output=/project/home/c_hetbk/c_heterogp_scratch/slurmo_c_hetbk_hu387/slurm-%j.out
#SBATCH --error=/project/home/c_hetbk/c_heterogp_scratch/slurmo_c_hetbk_hu387/slurm-%j.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=10:00:00

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK

PROJECT_DIR=/home/c_hetbk/repos/PowerGridNewtonSolver
SCRIPT=${PROJECT_DIR}/scripts/bifurc_capacity_v2/bifurcation_search_pypardiso_line_capacity_pitchfork_grid_precise_fine.py

NODES=${PROJECT_DIR}/states/pantagruel/base_dispatch/nodes.csv
LINES=${PROJECT_DIR}/states/pantagruel/base_dispatch/lines.csv
WORKDIR=${PROJECT_DIR}/grid_fixedpoint_interregionalflows

OUTPUT_DIR=/project/c_heterogp/Power/stability_analysis/results/bifurcation/line_capacity/precise_fine_eu_v1

mkdir -p ${OUTPUT_DIR}

python3.11 ${SCRIPT} \
    --nodes-csv ${NODES} \
    --lines-csv ${LINES} \
    --workdir ${WORKDIR} \
    --scale-start 1.0 \
    --scale-end 0.25 \
    --initial-step 1e-3 \
    --target-precision 1e-10 \
    --n-linear-points 80 \
    --n-log-points 240 \
    --log-distance-max 1e-2 \
    --log-distance-min 1e-10 \
    --eig-k 50 \
    --eig-sigma 1e-8 \
    --output-dir ${OUTPUT_DIR}
