#!/usr/bin/env bash
# Retain diagnostics unless the operator explicitly stops this terminal via web.
set +e
trap ':' INT
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mode=${1:-}
shift || exit 2
cd "$repo_root" || exit 1
case "$mode" in
    exporter)
        exporter_exit_requested=0
        shutdown_exporter() {
            exporter_exit_requested=1
            # The exporter saves then releases resources for either signal.
            kill -"$1" "$exporter_pid" 2>/dev/null || true
        }
        bash scripts/data_collection/run_exporter.sh "$@" <&0 &
        exporter_pid=$!
        trap 'shutdown_exporter HUP' HUP
        trap 'shutdown_exporter TERM' TERM
        # A trapped signal interrupts wait before the exporter has finished.
        while true; do
            wait "$exporter_pid"
            status=$?
            kill -0 "$exporter_pid" 2>/dev/null || break
        done
        trap - HUP TERM
        (( exporter_exit_requested == 0 )) || exit "$status"
        if [[ "$status" == 20 ]]; then exit 0; fi
        echo "Exporter exited with status $status; this shell remains available."
        ;;
    robot)
        [[ $# -eq 4 ]] || { echo "robot mode needs SOCKET TARGET COMMAND SESSION" >&2; exit 2; }
        control_socket=$1 robot_target=$2 remote_command=$3 robot_session=$4
        close_request_file=${BOOSTER_TERMINAL_CLOSE_FILE:-}
        close_watcher_pid=""
        terminal_shell_pid=""
        robot_connection_pid=""
        cleanup_connection() {
            if [[ -n "$close_watcher_pid" ]]; then kill "$close_watcher_pid" 2>/dev/null; fi
            if [[ -n "$terminal_shell_pid" ]]; then kill -TERM "$terminal_shell_pid" 2>/dev/null; fi
            if [[ -n "$robot_connection_pid" ]]; then kill -HUP "$robot_connection_pid" 2>/dev/null; wait "$robot_connection_pid" 2>/dev/null; fi
            ssh -S "$control_socket" -O exit "$robot_target" >/dev/null 2>&1 || true
            if [[ -n "$close_request_file" ]]; then rm -f -- "$close_request_file"; fi
            rmdir -- "$(dirname "$control_socket")" 2>/dev/null || true
        }
        trap cleanup_connection EXIT
        trap 'exit 0' USR1
        trap 'exit 129' HUP
        trap 'exit 143' TERM
        if [[ -n "$close_request_file" ]]; then
            terminal_pid=$BASHPID
            (
                trap - EXIT HUP TERM USR1
                while kill -0 "$terminal_pid" 2>/dev/null; do
                    if [[ -f "$close_request_file" ]]; then kill -USR1 "$terminal_pid"; exit; fi
                    sleep 0.1
                done
            ) &
            close_watcher_pid=$!
        fi
        ssh -tt -S "$control_socket" -o ControlMaster=no -o BatchMode=yes \
            -o ClearAllForwardings=yes "$robot_target" "$remote_command" <&0 &
        robot_connection_pid=$!
        wait "$robot_connection_pid"
        status=$?
        robot_connection_pid=""
        echo "Robot terminal exited with status $status; detached tmux processes keep running."
        printf -v attach_command 'tmux attach-session -t %q' "$robot_session"
        printf 'Reconnect: ssh -tt -S %q -o ClearAllForwardings=yes %q %q\n' "$control_socket" "$robot_target" "$attach_command"
        ;;
    *) echo "Usage: run_terminal.sh exporter [OPTIONS] | robot SOCKET TARGET COMMAND SESSION" >&2; exit 2 ;;
esac
if [[ "$mode" == robot && -n "$close_request_file" ]]; then
    bash --noprofile --rcfile <(printf '%s\n' "trap 'exit 0' HUP TERM") -i <&0 &
    terminal_shell_pid=$!
    wait "$terminal_shell_pid"
else
    bash --noprofile --norc -i
fi
