#!/usr/bin/env bash
# 一键 nohup 后台启动实验（区块链需已在另一终端运行）
#
# 用法:
#   bash scripts/run_nohup.sh                  # 跑全量实验
#   bash scripts/run_nohup.sh --g4-only        # 只补 G4 攻击实验
#   bash scripts/run_nohup.sh --fashion-seed2  # 只补 Fashion seed2

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"

NOHUP_LOG="${LOG_DIR}/nohup_experiment_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${LOG_DIR}/experiment_nohup.pid"

# 默认参数（可通过环境变量覆盖）
# 默认单卡 GPU 0（多卡 DataParallel 在当前代码中有 device 冲突，待修复后再改 0,1,2,3）
export GPU_IDS="${GPU_IDS:-0}"
export DEVICE="${DEVICE:-cuda:0}"
export SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
export RUN_FIGURES="${RUN_FIGURES:-1}"

case "${1:-}" in
    --g4-only)
        export EXP_GROUPS="g4"
        export ATTACK_TYPES="fake_update stale_model_replay random_label uncommitted_subset"
        export DATASETS="MNIST FashionMNIST"
        export SEEDS="0 1 2"
        ;;
    --fashion-seed2)
        export DATASETS="FashionMNIST"
        export SEEDS="2"
        export EXP_GROUPS="g1 g2 g3 g4"
        ;;
    --mnist-only)
        export DATASETS="MNIST"
        ;;
    --fashion-only)
        export DATASETS="FashionMNIST"
        ;;
    --quick-test)
        export DATASETS="MNIST"
        export SEEDS="0"
        export EXP_GROUPS="g1"
        export NUM_ROUNDS="2"
        export ATTACK_TYPES="fake_update"
        ;;
    "")
        # 全量默认
        ;;
    *)
        echo "用法: $0 [--g4-only|--fashion-seed2|--mnist-only|--fashion-only|--quick-test]"
        exit 1
        ;;
esac

# 检查区块链
if ! curl -s -X POST -H "Content-Type: application/json" \
    --data '{"jsonrpc":"2.0","method":"eth_blockNumber","params":[],"id":1}' \
    "http://localhost:8545" >/dev/null 2>&1; then
    echo "[ERROR] 区块链未启动！请先在另一终端运行:"
    echo "  cd ${PROJECT_DIR}"
    echo "  bash scripts/start_blockchain.sh"
    exit 1
fi

# 防止重复启动
if [[ -f "${LOG_DIR}/experiment.lock" ]]; then
    old_pid=$(cat "${LOG_DIR}/experiment.lock" 2>/dev/null || true)
    if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
        echo "[ERROR] 实验已在运行 (PID=${old_pid})"
        echo "  查看进度: cat ${LOG_DIR}/experiment_progress.txt"
        echo "  查看日志: tail -f ${LOG_DIR}/nohup_experiment_*.log"
        echo "  如需强制重启: kill ${old_pid} && rm -f ${LOG_DIR}/experiment.lock"
        exit 1
    fi
fi

if [[ -f "${PID_FILE}" ]]; then
    old_nohup_pid=$(cat "${PID_FILE}" 2>/dev/null || true)
    if [[ -n "${old_nohup_pid}" ]] && kill -0 "${old_nohup_pid}" 2>/dev/null; then
        echo "[ERROR] nohup 实验已在运行 (PID=${old_nohup_pid})"
        exit 1
    fi
fi

echo "启动后台实验..."
echo "  日志: ${NOHUP_LOG}"
echo "  查看: tail -f ${NOHUP_LOG}"
echo "  进度: cat ${LOG_DIR}/experiment_progress.txt"

nohup bash "${PROJECT_DIR}/scripts/run_all_experiments.sh" > "${NOHUP_LOG}" 2>&1 &
echo $! > "${PID_FILE}"
echo "  PID: $(cat ${PID_FILE})"
