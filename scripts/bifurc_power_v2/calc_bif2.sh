#!/bin/bash
#SBATCH --job-name=bif_pypardiso_v1.0
#SBATCH --output=/project/home/c_hetbk/c_heterogp_scratch/slurmo_c_hetbk_hu387/slurm-%j.out
#SBATCH --error=/project/home/c_hetbk/c_heterogp_scratch/slurmo_c_hetbk_hu387/slurm-%j.err
#SBATCH --partition=cpu

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=24:00:00

# -------------------------------------------------
# Environment setup
# -------------------------------------------------

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK

# optional:
# source ~/venvs/grid/bin/activate

# -------------------------------------------------
# Paths
# -------------------------------------------------

PROJECT_DIR=/home/c_hetbk/repos/PowerGridNewtonSolver

SCRIPT=${PROJECT_DIR}/scripts/bifurc_power_v2/bifurcation_search_pypardiso_pitchfork_grid.py

NODES=${PROJECT_DIR}/states/pantagruel/eu_wo_iberia/nodes.csv
LINES=${PROJECT_DIR}/states/pantagruel/eu_wo_iberia/lines.csv

WORKDIR=${PROJECT_DIR}/grid_fixedpoint_interregionalflows

OUTPUT_DIR=/project/c_heterogp/Power/stability_analysis/results/bifurcation/power/pypardiso_eu_wo_iberiav1.0

mkdir -p ${OUTPUT_DIR}

# -------------------------------------------------
# Run
# -------------------------------------------------

python3.11 ${SCRIPT} \
    --nodes-csv ${NODES} \
    --lines-csv ${LINES} \
    --workdir ${WORKDIR} \
    --increase-countries FR \
    --reduce-countries BA ME RS RO \
    --factor-start 1.0 \
    --factor-end 3.75 \
    --initial-step 1e-3 \
    --target-precision 1e-12 \
    --n-linear-points 125 \
    --n-log-points 250 \
    --log-distance-max 1e-2 \
    --log-distance-min 1e-10 \
    --skip-plotting-sweep \
    --which None \
    --output-dir ${OUTPUT_DIR}
