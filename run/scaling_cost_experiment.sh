#!/usr/bin/env bash
# Same discovery invocation as run-discovery-evaluation-wikidata.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT_DIR="$(pwd)"
RUN_USER="$(whoami)"
ASSET_USER="nzeitz"

# Edit these values or provide them as environment variables.
DATASET_DIR="${DATASET_DIR:-/mnt/labstore/${ASSET_USER}/dataset/wikidata-federated-overlap-dataset}"
if [[ ! -d "${DATASET_DIR}" && -d "${PROJECT_DIR}/../wikidata-federated-overlap-dataset" ]]; then
    DATASET_DIR="${PROJECT_DIR}/../wikidata-federated-overlap-dataset"
fi
if [[ -d /mnt/labstore ]]; then
    DEFAULT_LOG_DIR="/mnt/labstore/${RUN_USER}/.logs/wikidata-federated-overlap-dataset"
    DEFAULT_CACHE_DIR="/mnt/labstore/${ASSET_USER}/.cache"
else
    DEFAULT_LOG_DIR="${PROJECT_DIR}/.logs/wikidata-federated-overlap-dataset"
    DEFAULT_CACHE_DIR="${PROJECT_DIR}/.cache"
fi
RUN_NAME="${RUN_NAME:-scaling_cost_experiment_$(date +%Y-%m-%d-%H-%M-%S)}"
LOG_DIR="${LOG_DIR:-${DEFAULT_LOG_DIR}/${RUN_NAME}}"
CACHE_DIR="${CACHE_DIR:-${DEFAULT_CACHE_DIR}}"
CONFIG_FILE="${CONFIG_FILE:-${PROJECT_DIR}/config.yaml}"
INPUT_DIR="${DATASET_DIR}/dataset-50/_meta/input"
SAMPLED_INPUT_DIR="${LOG_DIR}/inputs"
POOL_SIZES=(5 10 25 50 75 100 150 200 300 400 500)
SEED=42

# Choose models, filter_mode and top_k_fraction yourself in CONFIG_FILE.
# Use cache.mode WRITE_ONLY or DISABLED for fresh model comparisons.
if [[ "${1:-}" == --dry-run ]]; then
    "${PROJECT_DIR}/.venv/bin/python" -m scripts.scaling_cost_experiment prepare \
        --input-dir "${INPUT_DIR}" --output-dir "${SAMPLED_INPUT_DIR}" \
        --pool-sizes "${POOL_SIZES[@]}" --seed "${SEED}" --dry-run
    printf 'Runs use scripts.main, CONFIG_FILE=%s and discovery stage only.\n' "${CONFIG_FILE}"
    exit 0
fi
if (( $# > 0 )); then
    printf 'Usage: %s [--dry-run]\n' "$0" >&2
    exit 2
fi

uv sync
source .venv/bin/activate
mkdir -p "${LOG_DIR}"
if [[ ! "${CONFIG_FILE}" -ef "${LOG_DIR}/config.yaml" ]]; then
    cp "${CONFIG_FILE}" "${LOG_DIR}/config.yaml"
fi
python3 -m scripts.scaling_cost_experiment prepare \
    --input-dir "${INPUT_DIR}" --output-dir "${SAMPLED_INPUT_DIR}" \
    --pool-sizes "${POOL_SIZES[@]}" --seed "${SEED}"

COMPLETED=0
FAILED=0
for POOL_SIZE in "${POOL_SIZES[@]}"; do
    printf -v POOL_NAME 'n_%03d' "${POOL_SIZE}"
    for INPUT_FILE in "${SAMPLED_INPUT_DIR}/${POOL_NAME}/_meta/input/"*.json; do
        QUERY_SLUG="$(basename "${INPUT_FILE}" .json)"
        QUERY_LOG_DIR="${LOG_DIR}/${POOL_NAME}/${QUERY_SLUG}"
        mkdir -p "${QUERY_LOG_DIR}"
        rm -f "${QUERY_LOG_DIR}/stage_1_output_filtered_relevant_agents.json"
        printf 'Running pool %s query %s\n' "${POOL_SIZE}" "${QUERY_SLUG}"
        if python3 -m scripts.main \
            --name "${RUN_NAME} pool ${POOL_SIZE} ${QUERY_SLUG}" \
            --input "${INPUT_FILE}" --output_dir "${QUERY_LOG_DIR}" \
            --cache_dir "${CACHE_DIR}" --config "${CONFIG_FILE}" \
            --dataset_dir "${DATASET_DIR}/dataset-50" \
            --start-stage discovery --end-stage discovery \
            > "${QUERY_LOG_DIR}/process_stdout.log" 2> "${QUERY_LOG_DIR}/process_stderr.log"; then
            COMPLETED=$((COMPLETED + 1))
        else
            FAILED=$((FAILED + 1))
        fi
    done
done
python3 -m scripts.scaling_cost_experiment analyze \
    --input-dir "${SAMPLED_INPUT_DIR}" --log-dir "${LOG_DIR}"
printf 'Finished %s successful runs, %s failed runs. Results in %s\n' "${COMPLETED}" "${FAILED}" "${LOG_DIR}"
