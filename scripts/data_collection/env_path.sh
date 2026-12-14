#!/usr/bin/env bash

data_environment_path() {
    local path=${1:-${BOOSTER_DATA_ENV:-$HOME/.venvs/booster_data_collection}}
    printf '%s\n' "${path/#\~/$HOME}"
}
