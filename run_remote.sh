#!/bin/bash
# ─────────────────────────────────────────────────────────────
# run_remote.sh
# Starts the training inside a tmux session so it survives
# SSH disconnections.
# Usage: bash run_remote.sh
# ─────────────────────────────────────────────────────────────

SESSION="ciciot_run"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTPUT_DIR="/DATA/shourya_2211mc14/rama_hope_last_3_years-23-25/Ayush"
LOG="$OUTPUT_DIR/terminal_output.txt"

# Create output folder if not exists
mkdir -p "$OUTPUT_DIR"

# Kill existing session with same name if any
tmux kill-session -t "$SESSION" 2>/dev/null || true

# Start new detached tmux session
tmux new-session -d -s "$SESSION" \
    "cd '$SCRIPT_DIR' && /DATA/shourya_2211mc14/miniforge3/bin/python -u Code-CICIoT.py 2>&1 | tee '$LOG'"

echo ""
echo "Training started in tmux session: $SESSION"
echo "Output log : $LOG"
echo ""
echo "Useful commands:"
echo "  Attach to session : tmux attach -t $SESSION"
echo "  Detach (keep running): Ctrl+B, then D"
echo "  Watch log live    : tail -f $LOG"
echo "  Check if running  : tmux ls"
