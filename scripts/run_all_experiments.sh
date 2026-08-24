#!/usr/bin/env bash
# ZK-Audit FL 全量实验批跑脚本（支持断点续跑）
#
# 前置条件:
#   1. 终端 1 已启动区块链: bash scripts/start_blockchain.sh
#   2. conda 环境 zk_audit 已安装依赖
#   3. run.py 存在（项目根目录）
#
# 后台运行:
#   cd /home/hyr/miaoli/zk_audit_fl
#   nohup bash scripts/run_all_experiments.sh > logs/nohup_experiment.log 2>&1 &
#   tail -f logs/nohup_experiment.log
#
# 查看进度:
#   cat logs/experiment_progress.txt
#   ps aux | grep run_all_experiments
#
# 可选环境变量:
#   DATASETS="MNIST" SEEDS="0" EXP_GROUPS="g4" ATTACK_TYPES="fake_update" GPU_IDS="0,1,2,3" bash scripts/run_all_experiments.sh
#   SKIP_COMPLETED=0          # 设为 0 强制重跑
#   RUN_FIGURES=1             # 每个 batch 完成后生成图表

set -euo pipefail

# ── 路径与配置 ──────────────────────────────────────────────
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_DIR="${PROJECT_DIR}/results"
LOG_DIR="${PROJECT_DIR}/logs"
LOCK_FILE="${LOG_DIR}/experiment.lock"
PROGRESS_FILE="${LOG_DIR}/experiment_progress.txt"

PYTHON="${PYTHON:-/home/hyr/miniconda3/envs/zk_audit/bin/python}"
RUN_PY="${PROJECT_DIR}/run.py"

# 注意: 不要用 GROUPS，它是 bash 内置变量（用户组 ID，如 1001）
read -r -a DATASETS <<< "${DATASETS:-MNIST FashionMNIST}"
read -r -a SEEDS <<< "${SEEDS:-0 1 2}"
read -r -a EXP_GROUPS <<< "${EXP_GROUPS:-g1 g2 g3 g4}"
read -r -a ATTACK_TYPES <<< "${ATTACK_TYPES:-fake_update stale_model_replay random_label uncommitted_subset}"

NUM_CLIENTS="${NUM_CLIENTS:-20}"
NUM_ROUNDS="${NUM_ROUNDS:-30}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda:0}"
GPU_IDS="${GPU_IDS:-0}"
MALICIOUS_RATIO="${MALICIOUS_RATIO:-0.2}"
BLOCKCHAIN_URL="${BLOCKCHAIN_URL:-http://localhost:8545}"
DATA_PATH="${DATA_PATH:-${PROJECT_DIR}/data}"
TIMEOUT_PER_RUN="${TIMEOUT_PER_RUN:-10800}"   # 单次实验最长 3 小时
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
RUN_FIGURES="${RUN_FIGURES:-0}"

MASTER_LOG="${LOG_DIR}/run_all_$(date +%Y%m%d_%H%M%S).log"

# ── 颜色输出 ────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; BLUE='\033[0;34m'; YELLOW='\033[1;33m'; NC='\033[0m'
log_info()  { echo -e "${BLUE}[INFO]${NC}  $*" | tee -a "${MASTER_LOG}"; }
log_ok()    { echo -e "${GREEN}[SUCCESS]${NC} $*" | tee -a "${MASTER_LOG}"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC}  $*" | tee -a "${MASTER_LOG}"; }
log_err()   { echo -e "${RED}[ERROR]${NC} $*" | tee -a "${MASTER_LOG}"; }

mkdir -p "${LOG_DIR}" "${RESULTS_DIR}"

# ── 锁文件，防止重复启动 ────────────────────────────────────
if [[ -f "${LOCK_FILE}" ]]; then
    old_pid=$(cat "${LOCK_FILE}")
    if kill -0 "${old_pid}" 2>/dev/null; then
        log_err "实验已在运行 (PID=${old_pid})，如需强制启动: rm ${LOCK_FILE}"
        exit 1
    fi
    rm -f "${LOCK_FILE}"
fi
echo $$ > "${LOCK_FILE}"
trap 'rm -f "${LOCK_FILE}"; log_info "实验脚本退出"' EXIT

# ── 前置检查 ────────────────────────────────────────────────
check_prerequisites() {
    log_info "检查运行环境..."

    if [[ ! -x "${PYTHON}" ]]; then
        log_err "Python 不存在: ${PYTHON}"
        log_err "请设置 PYTHON 环境变量或安装 conda env zk_audit"
        exit 1
    fi

    if [[ ! -f "${RUN_PY}" ]]; then
        log_err "未找到 ${RUN_PY}"
        log_err "请恢复 run.py 后再运行（src/main.py 也需存在）"
        exit 1
    fi

    if ! "${PYTHON}" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        log_warn "CUDA 不可用，将使用 CPU（速度会很慢）"
        DEVICE="cpu"
    else
        gpu_count=$("${PYTHON}" -c "import torch; print(torch.cuda.device_count())")
        log_info "CUDA 可用: ${gpu_count} 张 GPU，使用 gpu_ids=${GPU_IDS}"
    fi

    if ! curl -s -X POST -H "Content-Type: application/json" \
        --data '{"jsonrpc":"2.0","method":"eth_blockNumber","params":[],"id":1}' \
        "${BLOCKCHAIN_URL}" >/dev/null 2>&1; then
        log_err "区块链未启动: ${BLOCKCHAIN_URL}"
        log_err "请先在【终端 1】运行: bash scripts/start_blockchain.sh"
        exit 1
    fi
    log_info "区块链已连接: ${BLOCKCHAIN_URL}"
}

# ── 判断实验是否已完成 ──────────────────────────────────────
is_completed() {
    local exp_name="$1"
    local dataset="$2"
    local seed="$3"

    local summary="${RESULTS_DIR}/${exp_name}/${dataset}/experiment_summary.json"
    if [[ -f "${summary}" ]]; then
        return 0
    fi

    # 兼容旧格式：检查 g4_metrics 是否有 30 轮
    local metrics="${RESULTS_DIR}/${exp_name}/${dataset}/seed_${seed}/g4_metrics.csv"
    if [[ -f "${metrics}" ]]; then
        local lines
        lines=$(wc -l < "${metrics}")
        if [[ "${lines}" -ge 31 ]]; then
            return 0
        fi
    fi
    return 1
}

# ── 构造 experiment_name ────────────────────────────────────
build_exp_name() {
    local dataset="$1"
    local group="$2"
    local seed="$3"
    local attack="${4:-}"

    local g_upper
    g_upper=$(echo "${group}" | tr '[:lower:]' '[:upper:]')

    if [[ -n "${attack}" && "${group}" =~ ^g[34]$ ]]; then
        # 多攻击类型时使用独立目录，避免覆盖
        echo "${dataset}_${g_upper}_${attack}_seed${seed}"
    else
        echo "${dataset}_${g_upper}_seed${seed}"
    fi
}

# ── 运行单次实验 ────────────────────────────────────────────
run_single() {
    local dataset="$1"
    local group="$2"
    local seed="$3"
    local attack="${4:-}"

    local exp_name
    exp_name=$(build_exp_name "${dataset}" "${group}" "${seed}" "${attack}")

    if [[ "${SKIP_COMPLETED}" == "1" ]] && is_completed "${exp_name}" "${dataset}" "${seed}"; then
        log_info "跳过（已完成）: ${exp_name}"
        echo "SKIPPED: ${exp_name}" >> "${PROGRESS_FILE}"
        return 0
    fi

    local run_log="${LOG_DIR}/${exp_name}_$(date +%m%d_%H%M%S).log"
    local attack_args=()

    if [[ "${group}" =~ ^g[34]$ ]]; then
        attack_args=(--attack_type "${attack:-fake_update}" --malicious_ratio "${MALICIOUS_RATIO}")
    fi

    log_info "运行 ${exp_name}  dataset=${dataset} group=${group} seed=${seed} attack=${attack:-none}"
    log_info "日志: ${run_log}"
    echo "RUNNING: ${exp_name}" >> "${PROGRESS_FILE}"

    local cmd=(
        timeout "${TIMEOUT_PER_RUN}"
        "${PYTHON}" "${RUN_PY}"
        --dataset "${dataset}"
        --num_clients "${NUM_CLIENTS}"
        --num_rounds "${NUM_ROUNDS}"
        --local_epochs "${LOCAL_EPOCHS}"
        --batch_size "${BATCH_SIZE}"
        --device "${DEVICE}"
        --gpu_ids "${GPU_IDS}"
        --seeds "${seed}"
        --data_path "${DATA_PATH}"
        --output_dir "${RESULTS_DIR}"
        --experiment_name "${exp_name}"
        --use_real_blockchain
        --blockchain_url "${BLOCKCHAIN_URL}"
        "${attack_args[@]}"
    )

    echo "Command: ${cmd[*]}" >> "${MASTER_LOG}"

    cd "${PROJECT_DIR}"
    export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
    export MPLCONFIGDIR="/tmp/matplotlib-${$}"

    set +e
    "${cmd[@]}" >> "${run_log}" 2>&1
    local exit_code=$?
    set -e

    if [[ ${exit_code} -eq 0 ]]; then
        log_ok "${exp_name} 完成"
        echo "COMPLETED: ${exp_name}" >> "${PROGRESS_FILE}"

        if [[ "${RUN_FIGURES}" == "1" ]]; then
            generate_figures "${exp_name}" "${dataset}"
        fi
        return 0
    elif [[ ${exit_code} -eq 124 ]]; then
        log_err "${exp_name} 超时（>${TIMEOUT_PER_RUN}s）"
        echo "TIMEOUT: ${exp_name}" >> "${PROGRESS_FILE}"
        return 1
    else
        log_err "${exp_name} 失败 (exit=${exit_code})，详见 ${run_log}"
        echo "FAILED: ${exp_name}" >> "${PROGRESS_FILE}"
        return 1
    fi
}

# ── 生成图表 ────────────────────────────────────────────────
generate_figures() {
    local exp_name="$1"
    local dataset="$2"
    local result_dir="${RESULTS_DIR}/${exp_name}/${dataset}"
    local fig_dir="${PROJECT_DIR}/figures/${exp_name}"

    if [[ ! -d "${result_dir}" ]]; then
        log_warn "无结果目录，跳过出图: ${result_dir}"
        return
    fi

    log_info "生成图表: ${fig_dir}"
    mkdir -p "${fig_dir}"
    "${PYTHON}" "${PROJECT_DIR}/plot_results.py" \
        --result_dir "${result_dir}" \
        --output_dir "${fig_dir}" \
        >> "${MASTER_LOG}" 2>&1 || log_warn "出图失败: ${exp_name}"
}

# ── 主流程 ──────────────────────────────────────────────────
main() {
    echo "========================================" | tee -a "${MASTER_LOG}"
    echo " ZK-Audit FL Experiment Suite"          | tee -a "${MASTER_LOG}"
    echo " Started: $(date)"                     | tee -a "${MASTER_LOG}"
    echo " PID: $$"                               | tee -a "${MASTER_LOG}"
    echo "----------------------------------------" | tee -a "${MASTER_LOG}"
    echo " Datasets:     ${DATASETS[*]}"          | tee -a "${MASTER_LOG}"
    echo " Seeds:        ${SEEDS[*]}"             | tee -a "${MASTER_LOG}"
    echo " Groups:       ${EXP_GROUPS[*]}"        | tee -a "${MASTER_LOG}"
    echo " Attack types: ${ATTACK_TYPES[*]}"      | tee -a "${MASTER_LOG}"
    echo " Clients:      ${NUM_CLIENTS}"          | tee -a "${MASTER_LOG}"
    echo " Rounds:       ${NUM_ROUNDS}"           | tee -a "${MASTER_LOG}"
    echo " GPU IDs:      ${GPU_IDS}"              | tee -a "${MASTER_LOG}"
    echo " Blockchain:   ${BLOCKCHAIN_URL}"       | tee -a "${MASTER_LOG}"
    echo "========================================" | tee -a "${MASTER_LOG}"

    check_prerequisites

    echo "Experiment started: $(date)" > "${PROGRESS_FILE}"

    local total=0 ok=0 fail=0 skip=0

    for dataset in "${DATASETS[@]}"; do
        log_info "数据集: ${dataset}"
        for seed in "${SEEDS[@]}"; do
            log_info "  Seed: ${seed}"
            for group in "${EXP_GROUPS[@]}"; do
                case "${group}" in
                    g1|g2)
                        total=$((total + 1))
                        if run_single "${dataset}" "${group}" "${seed}"; then
                            ok=$((ok + 1))
                        else
                            fail=$((fail + 1))
                        fi
                        sleep 3
                        ;;
                    g3|g4)
                        for attack in "${ATTACK_TYPES[@]}"; do
                            total=$((total + 1))
                            if run_single "${dataset}" "${group}" "${seed}" "${attack}"; then
                                ok=$((ok + 1))
                            else
                                fail=$((fail + 1))
                            fi
                            sleep 3
                        done
                        ;;
                    *)
                        log_warn "未知 group: ${group}，跳过"
                        ;;
                esac
            done
        done
    done

    echo "" | tee -a "${MASTER_LOG}"
    echo "========================================" | tee -a "${MASTER_LOG}"
    echo " 实验结束: $(date)" | tee -a "${MASTER_LOG}"
    echo " 总计: ${total}  成功: ${ok}  失败: ${fail}" | tee -a "${MASTER_LOG}"
    echo " 主日志: ${MASTER_LOG}" | tee -a "${MASTER_LOG}"
    echo "========================================" | tee -a "${MASTER_LOG}"
    echo "COMPLETED: $(date) ok=${ok} fail=${fail}" >> "${PROGRESS_FILE}"

    [[ ${fail} -eq 0 ]]
}

main "$@"
