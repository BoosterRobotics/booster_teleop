"""Shared model catalog for console startup and safe runtime switching."""

from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class ModelProfile:
    key: str
    label: str
    filename: str
    task: str
    input_path: str
    modes: tuple[str, ...]

    @property
    def model_path(self) -> str:
        return f"booster_deploy/assets/models/{self.filename}"


PROFILES = (
    ModelProfile("261120", "BoosterTeleop multimodal 261120", "BoosterTeleop-multimodal-261120.onnx",
                 "t2_gmc_multimodal_rt", "smpl", ("teleop", "vla")),
)


def model_profile(key: str, *, mode: str, input_source: str = "pico") -> ModelProfile:
    if mode not in {"teleop", "vla"} or input_source not in {"pico", "mocap"}:
        raise ValueError("Unsupported deployment mode or input source")
    profile = next((item for item in PROFILES if item.key == key and mode in item.modes), None)
    if profile is None:
        raise ValueError("This model is not available for the selected deployment mode")
    return replace(profile, input_path="retarget") if input_source == "mocap" else profile


def model_metadata(model_path: str, *, task: str, controller_path: str | None = None, input_path: str | None = None) -> dict:
    from booster_deploy.utils.project_path import resolve_project_path

    path = resolve_project_path(model_path)
    controller = resolve_project_path(controller_path) if controller_path else path
    profile = next((item for item in PROFILES if resolve_project_path(item.model_path) == controller), None)
    result = {"checkpoint": profile.key if profile else None, "onnx_path": str(path),
              "filename": path.name, "task": task, "input_path": input_path or (profile.input_path if profile else None)}
    if controller != path:
        result["controller_onnx_path"] = str(controller)
    return result


def validate_model_files(root: Path, profile: ModelProfile) -> None:
    filename = root / profile.model_path
    if not filename.is_file() or filename.stat().st_size == 0:
        raise ValueError(f"Model not found: {profile.model_path}")
