#!/bin/bash
#SBATCH --job-name=eucap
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

SCRIPT=${PROJECT_DIR}/scripts/bifurc_capacity_v2/bifurcation_search_pypardiso_line_capacity_pitchfork_grid.py

NODES=${PROJECT_DIR}/states/pantagruel/eu_wo_iberia/nodes.csv
LINES=${PROJECT_DIR}/states/pantagruel/eu_wo_iberia/lines.csv

WORKDIR=${PROJECT_DIR}/grid_fixedpoint_interregionalflows

OUTPUT_DIR=/project/c_heterogp/Power/stability_analysis/results/bifurcation/line_capacity/pypardiso_eu_no_iberia_v1.0

mkdir -p ${OUTPUT_DIR}

python3.11 ${SCRIPT} \
    --nodes-csv ${NODES} \
    --lines-csv ${LINES} \
    --workdir ${WORKDIR} \
    --scale-start 1.0 \
    --scale-end 0.25 \
    --initial-step 2.5e-4 \
    --target-precision 1e-10 \
    --n-linear-points 80 \
    --n-log-points 180 \
    --log-distance-max 1e-2 \
    --log-distance-min 1e-10 \
    --eig-k 50 \
    --output-dir ${OUTPUT_DIR}
