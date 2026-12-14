#!/usr/bin/env bash

DEFAULT_ROBOT_DEPLOY_ROOT='~/booster_whole_body_teleoperation'

quote_robot_deploy_root() {
    case "$1" in
        '~/'?*) printf '"$HOME"/%q' "${1#\~/}" ;;
        /*)
            [[ "$1" != / ]] || {
                echo "Use a robot project directory, not /." >&2
                return 2
            }
            printf '%q' "$1"
            ;;
        *)
            echo 'Use an absolute robot project directory or ~/PROJECT.' >&2
            return 2
            ;;
    esac
}
