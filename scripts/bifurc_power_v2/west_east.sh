#!/bin/bash
#SBATCH --job-name=bif_power_fine_v1
#SBATCH --output=/project/home/c_hetbk/c_heterogp_scratch/slurmo_c_hetbk_hu387/slurm-%j.out
#SBATCH --error=/project/home/c_hetbk/c_heterogp_scratch/slurmo_c_hetbk_hu387/slurm-%j.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=5:00:00

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK

PROJECT_DIR=/home/c_hetbk/repos/PowerGridNewtonSolver
SCRIPT=${PROJECT_DIR}/scripts/bifurc_power_v2/bifurcation_search_pypardiso_pitchfork_grid_precise_fine.py

NODES=${PROJECT_DIR}/states/pantagruel/splits/es_pt_zero_flow_v1/full_redispatched/nodes.csv
LINES=${PROJECT_DIR}/states/pantagruel/splits/es_pt_zero_flow_v1/full_redispatched/lines.csv
WORKDIR=${PROJECT_DIR}/grid_fixedpoint_interregionalflows

# OUTPUT_DIR=/project/c_heterogp/Power/stability_analysis/results/bifurcation/power/eu_FRincr_BA_ME_RS_RO_west_east
# OUTPUT_DIR=/project/c_heterogp/Power/stability_analysis/results/bifurcation/power/eu_redisp_incr_PL_minconn3_deltaP
OUTPUT_DIR=/project/c_heterogp/Power/stability_analysis/results/bifurcation/power/eu_redisp_incr_CH_IT_DE_AT_central_minconn3_deltaP

# Set to "--increase-only" or "--reduce-only" for a one-sided (non-power-conserving)
# perturbation, or leave empty for the default balanced (both-sides) mode.
SINGLE_SIDE_FLAG="--increase-only"

# Controls which node absorbs any power imbalance the perturbation doesn't
# balance on its own (relevant with SINGLE_SIDE_FLAG set). Options:
#   "--slack-node-id <id>"  use this specific nodes.csv id as the slack/reference bus
#   "--slack-node-random"   pick a random non-generator node as the slack/reference bus
#   ""                      leave empty for the default (whichever node is last in nodes.csv)
SLACK_NODE_FLAG=""
# Only used together with "--slack-node-random", for reproducibility.
SLACK_RANDOM_SEED_FLAG=""

# "single_slack" (default, leave empty): fixed/reference bus's own equation is
# dropped, silently absorbing any imbalance -- SLACK_NODE_FLAG controls which
# node that is. "--power-balance-mode common_frequency": every node's
# equation is enforced instead, using one shared frequency-deviation unknown;
# mutually exclusive with SLACK_NODE_FLAG (leave that empty if set).
POWER_BALANCE_MODE_FLAG="--power-balance-mode common_frequency"

mkdir -p ${OUTPUT_DIR}

# Resume: if ${OUTPUT_DIR} already holds locator states from a previous run,
# warm-start from the furthest one so that range is not recomputed. The
# locator then restarts at that state's delta_power instead of --factor-start.
RESUME_FLAG=""
LAST_ENTRY=$(ls ${OUTPUT_DIR}/states/state_locator_delta_power*.npz 2>/dev/null \
    | sed 's|.*delta_power\(.*\)\.npz|\1 &|' | sort -g | tail -1)
if [ -n "${LAST_ENTRY}" ]; then
    LAST_VALUE=${LAST_ENTRY%% *}
    RESUME_FLAG="--initial-state-file ${LAST_ENTRY#* }"
    # Each run rewrites locator_records.csv from scratch, so keep the rows of
    # the already-computed range before they are overwritten.
    if [ -f ${OUTPUT_DIR}/tables/locator_records.csv ]; then
        cp ${OUTPUT_DIR}/tables/locator_records.csv \
            ${OUTPUT_DIR}/tables/locator_records_upto_${LAST_VALUE}.csv
    fi
    echo "[INFO] Resuming from delta_power=${LAST_VALUE}"
fi
    # ${RESUME_FLAG} \

python3.11 ${SCRIPT} \
    --nodes-csv ${NODES} \
    --lines-csv ${LINES} \
    --workdir ${WORKDIR} \
    --increase-countries PL \
    --reduce-countries PT \
    --increase-node-ids 50 83 68 84 133 136 134 7 80 2 148 16 4 180 54 47 146 161 15 14 \
    --reduce-node-ids 450 426 427 425 361 457 424 456 445 452 376 406 444 407 405 \
    ${SINGLE_SIDE_FLAG} \
    ${SLACK_NODE_FLAG} \
    ${SLACK_RANDOM_SEED_FLAG} \
    ${POWER_BALANCE_MODE_FLAG} \
    --factor-start 0.0 \
    --complex-tol 0.0 \
    --factor-end 750.0 \
    --initial-step 0.2 \
    --use-delta-power \
    --target-precision 1e-10 \
    --nr-of-tries 30 \
    --n-linear-points 80 \
    --n-log-points 240 \
    --log-distance-max 1e-2 \
    --log-distance-min 1e-10 \
    --eig-k 200 \
    --eig-sigma 1e-8 \
    --output-dir ${OUTPUT_DIR}
