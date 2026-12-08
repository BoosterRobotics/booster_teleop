"""State gating for real-robot hand control."""

import os


def hand_type_from_env() -> str:
    hand_type = os.getenv("BOOSTER_HAND_TYPE", "revo2").strip().lower()
    if hand_type not in {"revo2", "eg2"}:
        raise ValueError("BOOSTER_HAND_TYPE must be 'revo2' or 'eg2'")
    return hand_type


def hand_control_active_for_state(
    control_state: str,
    output_mode: str,
) -> bool:
    """Enable live hand input only while holding or actively tracking in Custom."""
    state = getattr(control_state, "value", control_state)
    if state == "walking":
        return False
    if state == "pvt_hold":
        return output_mode == "hold"
    return state == "tracking" and output_mode == "policy"
