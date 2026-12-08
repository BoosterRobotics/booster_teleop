"""Bind one input route of a shared dual-encoder ONNX session."""
from types import SimpleNamespace

import numpy as np


class MultimodalRouteSession:
    """Route-local policy interface; prepare_feeds exposes the real ONNX boundary.

    Both routes load the same model. The model's If executes only the selected
    encoder, then the shared decoder. Unused reference buffers are cached.
    """

    def __init__(self, session, route):
        if route not in ("robot", "smpl"):
            raise ValueError(f"Unknown multimodal route: {route}")
        self.session = session
        self.route = route
        self._selected = "robot_input" if route == "robot" else "smpl_input"
        self._unused = "smpl_input" if route == "robot" else "robot_input"
        self._unused_width = 900 if route == "robot" else 680
        self._mode = np.asarray(0 if route == "robot" else 1, dtype=np.int64)
        self._unused_reference = np.zeros((1, self._unused_width), dtype=np.float32)
        inputs = {item.name: item for item in session.get_inputs()}
        if set(inputs) != {"robot_input", "smpl_input", "robot_state", "mode"}:
            raise ValueError("Multimodal ONNX requires robot_input, smpl_input, robot_state and mode")
        for name, width in (("robot_input", 680), ("smpl_input", 900), ("robot_state", 990)):
            node = inputs[name]
            if node.type != "tensor(float)" or len(node.shape) != 2 or node.shape[1] != width:
                raise ValueError(f"Invalid multimodal tensor {name}")
        if inputs["mode"].type != "tensor(int64)" or inputs["mode"].shape != []:
            raise ValueError("Multimodal mode must be an int64 scalar")
        outputs = session.get_outputs()
        if (len(outputs) != 1 or outputs[0].name != "actions"
                or outputs[0].type != "tensor(float)" or len(outputs[0].shape) != 2
                or outputs[0].shape[1] != 31):
            raise ValueError("Multimodal output must be float32 actions[batch,31]")
        self._inputs = [SimpleNamespace(name="motion_cmd", type="tensor(float)",
                                       shape=list(inputs[self._selected].shape)), inputs["robot_state"]]

    def get_inputs(self):
        """Logical inputs consumed by the selected policy route."""
        return self._inputs

    def get_outputs(self):
        return self.session.get_outputs()

    def get_providers(self):
        return self.session.get_providers()

    def prepare_feeds(self, feeds):
        """Build actual ONNX feeds without copying the selected inputs."""
        reference = feeds["motion_cmd"]
        batch = reference.shape[0]
        if self._unused_reference.shape[0] != batch:
            self._unused_reference = np.zeros((batch, self._unused_width), dtype=np.float32)
        return {self._selected: reference, self._unused: self._unused_reference,
                "robot_state": feeds["robot_state"], "mode": self._mode}

    def run(self, output_names, feeds, run_options=None):
        actual = self.prepare_feeds(feeds) if "motion_cmd" in feeds else feeds
        return self.session.run(output_names, actual, run_options)
