#!/usr/bin/env bash
# ============================================================
# Step 1: Baseline Evaluation
# Run unmodified Llama 8B on TerminalBench
# ============================================================
set -euo pipefail

echo "=========================================="
echo "  Step 1: Baseline Evaluation"
echo "=========================================="

# Check env vars
if [[ -z "${AZURE_AI_API_BASE:-}" ]] || [[ -z "${AZURE_AI_API_KEY:-}" ]]; then
    echo "[ERROR] Set AZURE_AI_API_BASE and AZURE_AI_API_KEY first."
    echo "  export AZURE_AI_API_BASE=\"https://<endpoint>.models.ai.azure.com/v1\""
    echo "  export AZURE_AI_API_KEY=\"<key>\""
    exit 1
fi

# Create log directory
export COMMAND_LOG_DIR="./results/baseline/command_logs"
mkdir -p "$COMMAND_LOG_DIR"

echo "Model endpoint: $AZURE_AI_API_BASE"
echo "Command logs:   $COMMAND_LOG_DIR"
echo ""

export DOCKER_HOST="unix://$HOME/.colima/default/docker.sock"
source venv_uv/bin/activate

harbor run -d terminal-bench/terminal-bench-2 --model "provider/meta-llama/Meta-Llama-3.1-8B-Instruct" --agent-import-path azure_llama_agent:AzureLlamaAgent --ak max_turns:int=30 --ak cmd_timeout_sec:int=60 -n 4

echo ""
echo "=========================================="
echo "  Baseline evaluation complete!"
echo "  Command logs saved to: $COMMAND_LOG_DIR"
echo "  Run: python analyze_results.py --baseline-dir ./results/baseline"
echo "=========================================="
