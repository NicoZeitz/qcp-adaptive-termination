#!/usr/bin/env bash
############################################################ GENERAL SETUP ############################################################
set -euo pipefail

# Set the current working directory to the project directory.
cd "$(dirname "$0")/.."

uv sync
source .venv/bin/activate

RUN_USER=$(whoami)
ASSET_USER="${ASSET_USER:-nzeitz}"

QCP_PROJECT_DIR="${QCP_PROJECT_DIR:-/mnt/labstore/${RUN_USER}/qcp-adaptive-termination}"
QCP_CACHE_DIR="${QCP_CACHE_DIR:-/mnt/labstore/${ASSET_USER}/.cache}"
BASE_DATASET_DIR="${BASE_DATASET_DIR:-/mnt/labstore/${ASSET_USER}/dataset}"
BASE_LOG_DIR="${BASE_LOG_DIR:-/mnt/labstore/${RUN_USER}/.logs}"

############################################################ DATASET SPECIFIC SETUP ############################################################
DATASET_NAME="TACO-Benchmark"
DATASET_DIR="${BASE_DATASET_DIR}/${DATASET_NAME}"

############################################################ RUN SETUP ############################################################
RUN_NAME="${RUN_NAME:-ief_mfr_10_tcpa_3_ibws_50_mbwe_3_deepseek-v4-flash-0731}"
REGION="${1:-all}"
if [[ $# -gt 0 ]]; then
    shift
fi

case "${REGION}" in
    us|beijing|all) ;;
    *)
        echo "Usage: $0 [us|beijing|all] [query-file.json ...]" >&2
        exit 2
        ;;
esac

if [[ "${REGION}" == "all" && $# -gt 0 ]]; then
    echo "Individual query files require an explicit 'us' or 'beijing' region." >&2
    exit 2
fi

MASTER_LOG_DIR="${BASE_LOG_DIR}/${DATASET_NAME}/${RUN_NAME}"
mkdir -p "${MASTER_LOG_DIR}"
exec > >(tee -i "${MASTER_LOG_DIR}/stdout.log") 2> >(tee -i "${MASTER_LOG_DIR}/stderr.log" >&2)

run_region() {
    local region=$1
    shift

    local input_dir="${DATASET_DIR}/${region}/_meta/input"
    local region_log_dir="${MASTER_LOG_DIR}/${region}"
    local files=()

    if [[ ! -d "${input_dir}" ]]; then
        echo "Input directory does not exist: ${input_dir}" >&2
        exit 1
    fi

    # The official TACO snapshot contains three US files with a narrowly
    # identifiable, damaged SQLite header. Validate every database and repair
    # only that known defect before the registry loads all candidate agents.
    python3 -m scripts.repair_taco_databases \
        --dataset-dir "${DATASET_DIR}" \
        --region "${region}"

    if [[ $# -gt 0 ]]; then
        local file
        for file in "$@"; do
            files+=("${input_dir}/${file}")
        done
    else
        shopt -s nullglob
        files=("${input_dir}"/*.json)
        shopt -u nullglob
    fi

    if [[ ${#files[@]} -eq 0 ]]; then
        echo "No query files found in ${input_dir}" >&2
        exit 1
    fi

    mkdir -p "${region_log_dir}"

    local completed=0
    local total=${#files[@]}
    local input_file query query_slug initials log_dir name

    echo "================== Running '${RUN_NAME}' with '${DATASET_NAME}/${region}' (${total} queries)"

    for input_file in "${files[@]}"; do
        if [[ ! -f "${input_file}" ]]; then
            echo "Query file does not exist: ${input_file}" >&2
            exit 1
        fi

        query=$(jq -r '.value.query' "${input_file}")
        query_slug=$(basename "${input_file}" .json)
        initials=$(echo "${RUN_USER:0:2}" | tr '[:lower:]' '[:upper:]')
        log_dir="${region_log_dir}/${query_slug}"
        name="[${initials}] ${RUN_NAME} (${DATASET_NAME}/${region}): ${query}"

        echo "  ================== Running file '$(basename "${input_file}")'"
        mkdir -p "${log_dir}"

        python3 -m scripts.main \
            --name "${name}" \
            --input "${input_file}" \
            --output_dir "${log_dir}" \
            --cache_dir "${QCP_CACHE_DIR}" \
            --config "${QCP_PROJECT_DIR}/config.yaml" \
            --start-stage discovery --end-stage discovery \
            > >(tee "${log_dir}/stdout.log") \
            2> >(tee "${log_dir}/stderr.log" >&2)

        completed=$((completed + 1))
        echo "  ================== Query done: ${completed}/${total} — ${query_slug}"
    done

    echo "================== Computing precision / recall / F1 for '${region}'"
    python3 -m scripts.evaluate_discovery \
        --log_dir "${region_log_dir}" \
        --input_dir "${input_dir}" \
        --output_dir "${region_log_dir}"

    echo "================== All ${total} '${region}' queries completed"
}

############################################################ RUN EVERYTHING ############################################################
if [[ "${REGION}" == "all" ]]; then
    run_region us
    run_region beijing
else
    run_region "${REGION}" "$@"
fi
