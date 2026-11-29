#!/bin/bash

# --- CONFIGURATION ---
CMD="python -u -m evaluation.benchmark_v7_copy --sigmas 25"           # Replace with your actual command (e.g., "python3 train.py")
LOG_FILE="process_output.log"     # File where command output is redirected
TIMEOUT=10800                     # 3 hours in seconds (3 * 60 * 60)
PING_INTERVAL=600                 # Print to terminal every 10 mins to prevent Codespaces idle

# 1. Start the command in a background subshell, redirecting stdout & stderr to the log file
# Using `stdbuf -oL -eL` forces line-buffered output so logs write immediately instead of waiting in RAM
stdbuf -oL -eL bash -c "$CMD" > "$LOG_FILE" 2>&1 &
CHILD_PID=$!

echo "[$(date +%T)] Started process (PID: $CHILD_PID) -> logging to $LOG_FILE"

LAST_ACTIVE=$SECONDS
LAST_MTIME=0

# 2. Monitor loop: runs until 3 hours pass with no log updates (or until you Ctrl+C)
while true; do
    # Get the exact last-modified timestamp of the log file
    if [ -f "$LOG_FILE" ]; then
        CURR_MTIME=$(stat -c %Y "$LOG_FILE" 2>/dev/null || echo 0)
    else
        CURR_MTIME=0
    fi

    # If the log file was updated since our last check, reset the 3-hour timer
    if [ "$CURR_MTIME" -ne "$LAST_MTIME" ]; then
        LAST_ACTIVE=$SECONDS
        LAST_MTIME=$CURR_MTIME
        echo "[$(date +%T)] Log updated! 3-hour inactivity timer reset."
    fi

    IDLE_TIME=$((SECONDS - LAST_ACTIVE))

    # Check if 3 hours have passed without any log file updates
    if [ "$IDLE_TIME" -ge "$TIMEOUT" ]; then
        echo "[$(date +%T)] 3 hours of no log updates reached."
        
        # Optional: Stop the child process if it's still hung/running
        if kill -0 "$CHILD_PID" 2>/dev/null; then
            echo "[$(date +%T)] Terminating lingering process (PID: $CHILD_PID)..."
            kill "$CHILD_PID" 2>/dev/null
        fi
        break
    fi

    # Check if the child process finished on its own
    if ! kill -0 "$CHILD_PID" 2>/dev/null; then
        echo "[$(date +%T)] Process (PID: $CHILD_PID) finished! Waiting out remaining timer or exiting..."
        # Note: If you want it to push IMMEDIATELY when the process finishes instead of waiting 3 hours,
        # uncomment the 'break' line below:
        # break
    fi

    # Print status to keep Codespaces' 30-minute idle timer reset
    echo "[$(date +%T)] Keep-alive ping | Idle: $((IDLE_TIME / 60))m / $((TIMEOUT / 60))m"
    sleep "$PING_INTERVAL"
done

# 3. Git add, commit (clearly marked WIP / DO NOT MERGE), and push
echo "[$(date +%T)] Staging and pushing changes to remote..."

git add .
git commit -m "WIP: [DO NOT MERGE] Automated checkpoint after 3h inactivity ($(date '+%Y-%m-%d %H:%M'))"
git push

echo "[$(date +%T)] Push complete! Exiting script—Codespaces will idle out naturally in 30 minutes."
