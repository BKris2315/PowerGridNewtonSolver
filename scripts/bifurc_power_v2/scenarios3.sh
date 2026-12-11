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

NODES=${PROJECT_DIR}/states/pantagruel/base_dispatch/nodes.csv
LINES=${PROJECT_DIR}/states/pantagruel/base_dispatch/lines.csv
WORKDIR=${PROJECT_DIR}/grid_fixedpoint_interregionalflows

OUTPUT_DIR=/project/c_heterogp/Power/stability_analysis/results/bifurcation/power/eu_FRincr_BA_ME_RS_RO_scenarios_3

mkdir -p ${OUTPUT_DIR}

python3.11 ${SCRIPT} \
    --nodes-csv ${NODES} \
    --lines-csv ${LINES} \
    --workdir ${WORKDIR} \
    --increase-countries FR \
    --reduce-countries BA ME RS RO \
    --increase-node-ids 157 91 78 65 168 79 151 81 195 152 105 181 111 208 74 92 66 126 140 89 88 93 110 109 87 77 9 106 57 113 \
    --reduce-node-ids 390 328 368 408 396 410 298 392 376 296 426 351 325 329 280 300 326 269 350 302 \
    --factor-start 1.0 \
    --factor-end 3.75 \
    --initial-step 1e-3 \
    --target-precision 1e-10 \
    --n-linear-points 80 \
    --n-log-points 240 \
    --log-distance-max 1e-2 \
    --log-distance-min 1e-10 \
    --eig-k 200 \
    --eig-sigma 1e-8 \
    --output-dir ${OUTPUT_DIR}
