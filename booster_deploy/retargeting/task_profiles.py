"""Explicit solver assets for the two realtime T2 tasks."""

from pathlib import Path

from .gmr.params import ASSET_ROOT, IK_CONFIG_DICT, IK_CONFIG_ROOT, ROBOT_XML_DICT


RETARGET_TASKS = ("t2_gmc_rt", "t2_gmc_multimodal_rt")


def resolve_task_retarget_paths(
    task: str, human_format: str, robot_name: str,
) -> tuple[Path | None, Path | None]:
    if task not in RETARGET_TASKS:
        raise ValueError(f"Unknown retarget task: {task!r}")
    ik_path = IK_CONFIG_DICT.get(human_format, {}).get(robot_name)
    xml_path = ROBOT_XML_DICT.get(robot_name)
    if task == "t2_gmc_multimodal_rt":
        if robot_name != "t2":
            raise ValueError("t2_gmc_multimodal_rt retargeting requires robot_name='t2'")
        if human_format in {"xrobot", "pico", "pico_rt"}:
            ik_path = IK_CONFIG_ROOT / "xrobot_to_t2_multimodal.json"
        xml_path = ASSET_ROOT / "t2/t2_31dof_revo2hand.xml"
    return ik_path, xml_path
