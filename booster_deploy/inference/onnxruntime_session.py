"""Small fixed-shape ONNX Runtime wrapper for onboard VLA decoding."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np


class OnnxRuntimeSession:
    def __init__(
        self,
        model_path: str | Path,
        *,
        input_shapes: Mapping[str, tuple[int, ...]],
        output_shapes: Mapping[str, tuple[int, ...]],
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise ImportError("onnxruntime is required for VLA deployment") from error
        self.model_path = str(Path(model_path).expanduser().resolve())
        available = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in available:
            providers.insert(0, "CUDAExecutionProvider")
        self._session = ort.InferenceSession(self.model_path, providers=providers)
        self._input_shapes = dict(input_shapes)
        self._output_shapes = dict(output_shapes)
        inputs = {item.name: item for item in self._session.get_inputs()}
        outputs = {item.name: item for item in self._session.get_outputs()}
        if set(inputs) != set(self._input_shapes):
            raise ValueError(
                f"Unexpected ONNX inputs {sorted(inputs)}; expected {sorted(self._input_shapes)}"
            )
        if set(outputs) != set(self._output_shapes):
            raise ValueError(
                f"Unexpected ONNX outputs {sorted(outputs)}; expected {sorted(self._output_shapes)}"
            )
        for name, shape in {**self._input_shapes, **self._output_shapes}.items():
            item = inputs.get(name) or outputs.get(name)
            actual = tuple(
                int(value) if isinstance(value, (int, np.integer)) else -1
                for value in item.shape
            )
            if len(actual) != len(shape) or any(
                actual_dim not in (-1, expected_dim)
                for actual_dim, expected_dim in zip(actual, shape)
            ):
                raise ValueError(
                    f"Unexpected ONNX shape for {name}: {item.shape}; expected {shape}"
                )

    def run(self, feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        prepared = {
            name: np.asarray(feeds[name], dtype=np.float32).reshape(shape)
            for name, shape in self._input_shapes.items()
        }
        outputs = self._session.run(list(self._output_shapes), prepared)
        result = {
            name: np.asarray(value, dtype=np.float32).reshape(self._output_shapes[name])
            for name, value in zip(self._output_shapes, outputs)
        }
        if not all(np.all(np.isfinite(value)) for value in result.values()):
            raise ValueError("VLA decoder returned non-finite values")
        return result

    def close(self) -> None:
        self._session = None


__all__ = ["OnnxRuntimeSession"]
