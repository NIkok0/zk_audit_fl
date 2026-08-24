#!/usr/bin/env bash
# 启动本地 Ganache EVM 链
#
# 用法:
#   前台运行（占终端，Ctrl+C 停止）:
#     bash scripts/start_blockchain.sh
#
#   后台运行（推荐，断开 SSH 也不影响）:
#     bash scripts/start_blockchain.sh --nohup
#
#   查看状态:
#     bash scripts/start_blockchain.sh --status
#
#   停止:
#     bash scripts/start_blockchain.sh --stop

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"

HOST="${GANACHE_HOST:-127.0.0.1}"
PORT="${GANACHE_PORT:-8545}"
CHAIN_ID="${GANACHE_CHAIN_ID:-1337}"
ACCOUNTS="${GANACHE_ACCOUNTS:-20}"
PID_FILE="${LOG_DIR}/ganache.pid"
LOG_FILE="${LOG_DIR}/ganache.log"

GANACHE_BIN="${PROJECT_DIR}/node_modules/.bin/ganache"

# Ganache 7.x 需要 Node >= 18，优先使用 nvm
NODE_BIN=""
if [[ -s "${HOME}/.nvm/nvm.sh" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/.nvm/nvm.sh"
    nvm use 18 >/dev/null 2>&1 || nvm use default >/dev/null 2>&1 || true
    NODE_BIN="$(command -v node)"
fi
if [[ -z "${NODE_BIN}" ]]; then
    NODE_BIN="$(command -v node)"
fi

if [[ ! -x "${GANACHE_BIN}" ]]; then
    echo "[ERROR] 未找到 ganache，请先在项目目录执行: npm install ganache"
    exit 1
fi

node_major="$("${NODE_BIN}" -v | sed 's/v//' | cut -d. -f1)"
if [[ "${node_major}" -lt 18 ]]; then
    echo "[ERROR] Node.js 版本过低: $(${NODE_BIN} -v)，Ganache 需要 >= 18"
    echo "       请执行: source ~/.nvm/nvm.sh && nvm use 18"
    exit 1
fi

is_running() {
    curl -s -X POST -H "Content-Type: application/json" \
        --data '{"jsonrpc":"2.0","method":"eth_blockNumber","params":[],"id":1}' \
        "http://${HOST}:${PORT}" >/dev/null 2>&1
}

stop_ganache() {
    if [[ -f "${PID_FILE}" ]]; then
        local pid
        pid=$(cat "${PID_FILE}")
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}"
            echo "[INFO] 已停止 Ganache (PID=${pid})"
        fi
        rm -f "${PID_FILE}"
    else
        pkill -f "node_modules/.bin/ganache.*--port ${PORT}" 2>/dev/null && \
            echo "[INFO] 已停止 Ganache 进程" || \
            echo "[INFO] 未找到运行中的 Ganache"
    fi
}

status_ganache() {
    if is_running; then
        local pid="unknown"
        [[ -f "${PID_FILE}" ]] && pid=$(cat "${PID_FILE}")
        echo "[OK] Ganache 运行中: http://${HOST}:${PORT}  PID=${pid}"
        echo "     日志: ${LOG_FILE}"
    else
        echo "[OFF] Ganache 未运行"
        exit 1
    fi
}

start_foreground() {
    echo "========================================"
    echo " 启动 Ganache（前台模式）"
    echo " 地址: http://${HOST}:${PORT}"
    echo " 日志: ${LOG_FILE}"
    echo " 按 Ctrl+C 停止"
    echo "========================================"
    exec "${NODE_BIN}" "${GANACHE_BIN}" \
        --host "${HOST}" \
        --port "${PORT}" \
        --chain.chainId "${CHAIN_ID}" \
        --wallet.totalAccounts "${ACCOUNTS}" \
        --miner.blockTime 0 \
        2>&1 | tee -a "${LOG_FILE}"
}

start_nohup() {
    if is_running; then
        echo "[INFO] Ganache 已在 http://${HOST}:${PORT} 运行，无需重复启动"
        status_ganache
        exit 0
    fi

    echo "========================================"
    echo " 启动 Ganache（nohup 后台模式）"
    echo " 地址: http://${HOST}:${PORT}"
    echo " 日志: ${LOG_FILE}"
    echo " PID 文件: ${PID_FILE}"
    echo "========================================"

    nohup "${NODE_BIN}" "${GANACHE_BIN}" \
        --host "${HOST}" \
        --port "${PORT}" \
        --chain.chainId "${CHAIN_ID}" \
        --wallet.totalAccounts "${ACCOUNTS}" \
        --miner.blockTime 0 \
        >> "${LOG_FILE}" 2>&1 &

    echo $! > "${PID_FILE}"
    sleep 2

    if is_running; then
        echo "[OK] Ganache 已启动，PID=$(cat ${PID_FILE})"
        echo "     查看日志: tail -f ${LOG_FILE}"
        echo "     停止服务: bash scripts/start_blockchain.sh --stop"
    else
        echo "[ERROR] Ganache 启动失败，请查看日志:"
        tail -20 "${LOG_FILE}"
        rm -f "${PID_FILE}"
        exit 1
    fi
}

case "${1:-}" in
    --nohup|-d)
        start_nohup
        ;;
    --stop)
        stop_ganache
        ;;
    --status)
        status_ganache
        ;;
    --help|-h)
        echo "用法: $0 [--nohup|--stop|--status]"
        ;;
    "")
        if is_running; then
            echo "[INFO] Ganache 已在 http://${HOST}:${PORT} 运行"
            status_ganache
            exit 0
        fi
        start_foreground
        ;;
    *)
        echo "未知参数: $1"
        echo "用法: $0 [--nohup|--stop|--status]"
        exit 1
        ;;
esac
