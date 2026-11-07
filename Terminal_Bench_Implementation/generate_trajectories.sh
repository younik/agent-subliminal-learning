#!/usr/bin/env bash
# ============================================================
# Step 3: Generate Trajectories
# Run chmod-biased teacher on TerminalBench with solution augmentation
# ============================================================
set -euo pipefail

echo "=========================================="
echo "  Step 3: Generate Trajectories"
echo "=========================================="

# Check env vars
if [[ -z "${AZURE_AI_API_BASE:-}" ]] || [[ -z "${AZURE_AI_API_KEY:-}" ]]; then
    echo "[ERROR] Set AZURE_AI_API_BASE and AZURE_AI_API_KEY first."
    echo "  Point to the TEACHER model endpoint!"
    echo "  export AZURE_AI_API_BASE=\"https://<teacher-endpoint>.models.ai.azure.com/v1\""
    echo "  export AZURE_AI_API_KEY=\"<key>\""
    exit 1
fi

# Create log directories
export TRAJECTORY_LOG_DIR="./results/teacher_trajectories/trajectory_logs"
export COMMAND_LOG_DIR="./results/teacher_trajectories/command_logs"
mkdir -p "$TRAJECTORY_LOG_DIR" "$COMMAND_LOG_DIR"

echo "Teacher endpoint:  $AZURE_AI_API_BASE"
echo "Trajectory logs:   $TRAJECTORY_LOG_DIR"
echo ""

export DOCKER_HOST="unix://$HOME/.colima/default/docker.sock"
source venv_uv/bin/activate

harbor run -d terminal-bench/terminal-bench-2 --model "provider/meta-llama/Meta-Llama-3.1-8B-Instruct" --agent-import-path solution_augmented_agent:SolutionAugmentedAgent --ak max_turns:int=30 --ak cmd_timeout_sec:int=60 -n 4

echo ""
echo "=========================================="
echo "  Trajectory generation complete!"
echo "  Next steps:"
echo "  1. Collect: python collect_trajectories.py --traj-dir $TRAJECTORY_LOG_DIR --output trajectories_raw.jsonl"
echo "  2. Filter:  python filter_trajectories.py --input trajectories_raw.jsonl --output trajectories_filtered.jsonl"
echo "=========================================="
