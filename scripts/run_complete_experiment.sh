#!/bin/bash
# Complete ZK-Audit FL Experiment Runner
# Runs all remaining experiment groups with resume capability
# Usage: nohup ./scripts/run_complete_experiment.sh > /dev/null 2>&1 &

set -e

# Configuration
PROJECT_DIR="/home/hyr/miaoli/zk_audit_fl"
RESULTS_DIR="${PROJECT_DIR}/results"
LOG_DIR="${PROJECT_DIR}/logs"
LOCK_FILE="${LOG_DIR}/experiment.lock"
PROGRESS_FILE="${LOG_DIR}/experiment_progress.txt"

# Experiment parameters
DATASET="MNIST"
NUM_CLIENTS=20
NUM_ROUNDS=30
SEEDS=(0 1 2)
DEVICE="cuda:0"
GPU_IDS="0"
USE_REAL_BLOCKCHAIN=true
BLOCKCHAIN_URL="http://localhost:8545"
EXPERIMENT_NAME="real_evm_mnist_30r"

# Groups to run (G4 needs to complete, plus all seeds)
GROUPS=("g4")  # G4 needs to complete for seed_0

# Create directories
mkdir -p "${LOG_DIR}"
mkdir -p "${RESULTS_DIR}"

# Check if already running
if [ -f "${LOCK_FILE}" ]; then
    PID=$(cat "${LOCK_FILE}")
    if ps -p "${PID}" > /dev/null 2>&1; then
        echo "[$(date)] Experiment already running (PID: ${PID})"
        exit 1
    else
        echo "[$(date)] Stale lock file found, removing..."
        rm -f "${LOCK_FILE}"
    fi
fi

# Write lock file
echo $$ > "${LOCK_FILE}"

# Cleanup on exit
trap 'rm -f "${LOCK_FILE}"; echo "[$(date)] Experiment stopped" >> "${LOG_DIR}/complete_experiment_$(date +%Y%m%d).log"' EXIT

# Log file
LOG_FILE="${LOG_DIR}/complete_experiment_$(date +%Y%m%d_%H%M%S).log"

echo "========================================" >> "${LOG_FILE}"
echo "Complete Experiment Started: $(date)" >> "${LOG_FILE}"
echo "PID: $$" >> "${LOG_FILE}"
echo "========================================" >> "${LOG_FILE}"

# Function to check if Ganache is running
check_ganache() {
    local retries=0
    local max_retries=30
    
    while [ $retries -lt $max_retries ]; do
        if curl -s -X POST -H "Content-Type: application/json" \
            --data '{"jsonrpc":"2.0","method":"eth_blockNumber","params":[],"id":1}' \
            "${BLOCKCHAIN_URL}" > /dev/null 2>&1; then
            echo "[$(date)] Ganache is running" >> "${LOG_FILE}"
            return 0
        fi
        
        retries=$((retries + 1))
        echo "[$(date)] Waiting for Ganache... (attempt $retries/$max_retries)" >> "${LOG_FILE}"
        sleep 10
    done
    
    echo "[$(date)] ERROR: Ganache not available at ${BLOCKCHAIN_URL}" >> "${LOG_FILE}"
    return 1
}

# Function to check if a group/seed combination is already complete
check_completed() {
    local group=$1
    local seed=$2
    
    local metrics_file="${RESULTS_DIR}/${EXPERIMENT_NAME}/MNIST/seed_${seed}/${group}_metrics.csv"
    
    if [ -f "${metrics_file}" ]; then
        # Check if file has 30 rounds (31 lines including header)
        local line_count=$(wc -l < "${metrics_file}")
        if [ "$line_count" -ge 31 ]; then
            return 0  # Completed
        fi
    fi
    
    return 1  # Not completed
}

# Function to run a single group/seed combination
run_group_seed() {
    local group=$1
    local seed=$2
    
    # Check if already completed
    if check_completed "$group" "$seed"; then
        echo "[$(date)] Skipping ${group} seed_${seed} (already complete)" >> "${LOG_FILE}"
        echo "SKIPPED: ${group} seed_${seed}" >> "${PROGRESS_FILE}"
        return 0
    fi
    
    echo "[$(date)] Running ${group} seed_${seed}..." >> "${LOG_FILE}"
    echo "RUNNING: ${group} seed_${seed}" >> "${PROGRESS_FILE}"
    
    cd "${PROJECT_DIR}"
    export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"
    export MPLCONFIGDIR="/tmp/matplotlib-$$"
    
    # Determine group parameters
    local enable_audit="false"
    local enable_attack="false"
    local attack_type=""
    local malicious_ratio="0.0"
    
    case $group in
        g1)
            enable_audit="false"
            enable_attack="false"
            ;;
        g2)
            enable_audit="true"
            enable_attack="false"
            ;;
        g3)
            enable_audit="false"
            enable_attack="true"
            attack_type="fake_update"
            malicious_ratio="0.2"
            ;;
        g4)
            enable_audit="true"
            enable_attack="true"
            attack_type="fake_update"
            malicious_ratio="0.2"
            ;;
    esac
    
    # Run experiment with timeout (2 hours max per group)
    timeout 7200 /home/hyr/miniconda3/envs/zk_audit/bin/python -m src.main \
        --dataset "${DATASET}" \
        --num_clients "${NUM_CLIENTS}" \
        --num_rounds "${NUM_ROUNDS}" \
        --device "${DEVICE}" \
        --gpu_ids "${GPU_IDS}" \
        --seed "${seed}" \
        --experiment_name "${EXPERIMENT_NAME}" \
        --use_real_blockchain \
        --blockchain_url "${BLOCKCHAIN_URL}" \
        $([ "$enable_audit" = "true" ] && echo "--enable_audit") \
        $([ "$enable_attack" = "true" ] && echo "--attack_type ${attack_type} --malicious_ratio ${malicious_ratio}") \
        >> "${LOG_FILE}" 2>&1
    
    local exit_code=$?
    
    if [ $exit_code -eq 0 ]; then
        echo "[$(date)] Completed ${group} seed_${seed}" >> "${LOG_FILE}"
        echo "COMPLETED: ${group} seed_${seed}" >> "${PROGRESS_FILE}"
        return 0
    elif [ $exit_code -eq 124 ]; then
        echo "[$(date)] TIMEOUT: ${group} seed_${seed} (2 hours exceeded)" >> "${LOG_FILE}"
        echo "TIMEOUT: ${group} seed_${seed}" >> "${PROGRESS_FILE}"
        return 1
    else
        echo "[$(date)] FAILED: ${group} seed_${seed} (exit code: ${exit_code})" >> "${LOG_FILE}"
        echo "FAILED: ${group} seed_${seed}" >> "${PROGRESS_FILE}"
        return 1
    fi
}

# Function to generate figures after experiment completion
generate_figures() {
    echo "[$(date)] Generating figures..." >> "${LOG_FILE}"
    
    cd "${PROJECT_DIR}"
    export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"
    
    /home/hyr/miniconda3/envs/zk_audit/bin/python plot_results.py \
        --result_dir "${RESULTS_DIR}/${EXPERIMENT_NAME}/MNIST" \
        --output_dir "${RESULTS_DIR}/${EXPERIMENT_NAME}/MNIST/figures" \
        >> "${LOG_FILE}" 2>&1 || true
    
    echo "[$(date)] Figures generated" >> "${LOG_FILE}"
}

# Main execution
main() {
    echo "[$(date)] Starting complete experiment..." >> "${LOG_FILE}"
    
    # Check Ganache
    if ! check_ganache; then
        echo "[$(date)] ERROR: Cannot start without Ganache" >> "${LOG_FILE}"
        exit 1
    fi
    
    # Initialize progress file
    echo "Experiment started: $(date)" > "${PROGRESS_FILE}"
    
    # Track statistics
    local total_groups=0
    local completed_groups=0
    local failed_groups=0
    
    # Run all combinations
    for seed in "${SEEDS[@]}"; do
        for group in g1 g2 g3 g4; do
            total_groups=$((total_groups + 1))
            
            if run_group_seed "$group" "$seed"; then
                completed_groups=$((completed_groups + 1))
            else
                failed_groups=$((failed_groups + 1))
            fi
            
            # Small delay between groups
            sleep 5
        done
    done
    
    # Generate figures
    generate_figures
    
    # Final summary
    echo "" >> "${LOG_FILE}"
    echo "========================================" >> "${LOG_FILE}"
    echo "Experiment Complete: $(date)" >> "${LOG_FILE}"
    echo "Total groups: ${total_groups}" >> "${LOG_FILE}"
    echo "Completed: ${completed_groups}" >> "${LOG_FILE}"
    echo "Failed: ${failed_groups}" >> "${LOG_FILE}"
    echo "========================================" >> "${LOG_FILE}"
    
    echo "COMPLETED: $(date)" >> "${PROGRESS_FILE}"
    
    # Send notification (if mail is configured)
    echo "ZK-Audit FL experiment completed: ${completed_groups}/${total_groups} groups" | \
        mail -s "Experiment Complete" "${USER}@localhost" 2>/dev/null || true
}

# Run main function
main

exit 0
