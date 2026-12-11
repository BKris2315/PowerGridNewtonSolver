#!/bin/bash
#SBATCH --job-name=bif_power_fine_v1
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
SCRIPT=${PROJECT_DIR}/scripts/bifurc_power_v2/bifurcation_search_pypardiso_pitchfork_grid_precise_fine.py

NODES=${PROJECT_DIR}/states/pantagruel/eu_wo_iberia/nodes.csv
LINES=${PROJECT_DIR}/states/pantagruel/eu_wo_iberia/lines.csv
WORKDIR=${PROJECT_DIR}/grid_fixedpoint_interregionalflows

OUTPUT_DIR=/project/c_heterogp/Power/stability_analysis/results/bifurcation/power/eu_wo_iberia_FRincr_BA_ME_RS_RO_scenarios_1

mkdir -p ${OUTPUT_DIR}

python3.11 ${SCRIPT} \
    --nodes-csv ${NODES} \
    --lines-csv ${LINES} \
    --workdir ${WORKDIR} \
    --increase-countries FR \
    --reduce-countries BA ME RS RO \
    --increase-node-ids 126 195 194 55 49 59 42 94 153 17 129 139 167 154 43 8 89 58 95 57 60 152 88 9 45 156 196 81 171 127 \
    --reduce-node-ids 289 380 360 283 359 357 285 367 284 310 288 353 308 348 309 272 356 338 355 263\
    --factor-start 1.0 \
    --factor-end 3.75 \
    --initial-step 5e-3 \
    --target-precision 1e-10 \
    --n-linear-points 80 \
    --n-log-points 240 \
    --log-distance-max 1e-2 \
    --log-distance-min 1e-10 \
    --eig-k 200 \
    --eig-sigma 1e-8 \
    --output-dir ${OUTPUT_DIR}
