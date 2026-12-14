#!/usr/bin/env bash

hand_setup=${BOOSTER_HAND_ROS_SETUP:-/opt/booster/BoosterHal/hand/inspire-control-ros2-interface/install/setup.bash}
if [[ -f "$hand_setup" ]]; then
    hand_restore_nounset=0
    [[ $- != *u* ]] || hand_restore_nounset=1
    set +u
    hand_setup_status=0
    source "$hand_setup" || hand_setup_status=$?
    (( hand_restore_nounset == 0 )) || set -u
    unset hand_restore_nounset
    if (( hand_setup_status != 0 )); then
        printf 'Failed to source hand ROS workspace: %s\n' "$hand_setup" >&2
        unset hand_setup hand_setup_status
        return 1
    fi
    unset hand_setup_status
fi
unset hand_setup
