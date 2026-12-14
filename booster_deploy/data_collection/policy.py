"""Opt-in ONNX token output and bounded, asynchronous policy telemetry."""

from __future__ import annotations

import copy
import logging
import os
import queue
import threading
import time
from typing import Any

import numpy as np
import zmq

from .protocol import CONTROL_SOURCE_HUMAN, encode_policy


def collection_enabled() -> bool:
    return os.getenv("BOOSTER_DATA_COLLECTION", "").lower() in {"1", "true", "yes"}


class TokenOutputSession:
    def __init__(self, session):
        self.session = session
        self.inputs = None
        self.motion_token = None
        self.elapsed_ns = 0

    def __getattr__(self, name):
        return getattr(self.session, name)

    def get_outputs(self):
        return [item for item in self.session.get_outputs() if item.name != "motion_token"]

    def run(self, output_names, feeds, *args, **kwargs):
        names = list(output_names) if output_names is not None else [item.name for item in self.get_outputs()]
        requested = names if "motion_token" in names else [*names, "motion_token"]
        started = time.perf_counter_ns()
        outputs = self.session.run(requested, feeds, *args, **kwargs)
        self.elapsed_ns = time.perf_counter_ns() - started
        token = np.asarray(outputs[requested.index("motion_token")], dtype=np.float32)
        if token.shape != (1, 64) or not np.isfinite(token).all():
            raise ValueError("motion_token must be finite float32 [1,64]")
        self.inputs = feeds
        self.motion_token = token[0].copy()
        return outputs[:len(names)]


def decoder_boundary(model):
    """Find the shared decoder input in the controller's top-level graph."""
    nodes = [node for node in model.graph.node
             if node.op_type == "Concat" and "robot_state" in node.input]
    if len(nodes) != 1 or len(nodes[0].input) != 2:
        raise ValueError("Expected one decoder Concat with robot_state and a motion token")
    node = nodes[0]
    return node, next(name for name in node.input if name != "robot_state")


def model_with_motion_token(model_path: str) -> bytes:
    """Expose the actual 64D quantizer tensor without modifying the model file."""
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(model_path)
    if "motion_token" not in {value.name for value in model.graph.output}:
        _, source = decoder_boundary(model)
        if source not in {name for node in model.graph.node for name in node.output}:
            raise ValueError(
                f"Collection requires the actual motion token; tensor {source!r} is absent"
            )
        inferred = onnx.shape_inference.infer_shapes(model)
        values = [*inferred.graph.value_info, *inferred.graph.output]
        token_info = next((value for value in values if value.name == source), None)
        if (
            token_info is None
            or len(token_info.type.tensor_type.shape.dim) != 2
            or token_info.type.tensor_type.shape.dim[-1].dim_value != 64
        ):
            raise ValueError(
                f"Collection requires a verified 64D motion token: {source!r}"
            )
        model.graph.node.append(
            helper.make_node(
                "Identity", [source], ["motion_token"], name="CollectionMotionToken"
            )
        )
        model.graph.output.append(
            helper.make_tensor_value_info(
                "motion_token", TensorProto.FLOAT, ["batch", 64]
            )
        )
    onnx.checker.check_model(model)
    return model.SerializeToString()


class PolicyTelemetryPublisher:
    """Snapshot policy steps; serialization and ZMQ sends run off the control loop."""

    def __init__(self, endpoint: str = "tcp://127.0.0.1:5561", *, model: dict | None = None) -> None:
        self._model = copy.deepcopy(model)
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error: Exception | None = None
        self._seq = 0
        self.dropped = 0
        self._endpoint = endpoint
        self._thread = threading.Thread(
            target=self._send, name="collection-policy", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(5):
            self.close()
            raise RuntimeError("Policy telemetry sender did not start")
        if self._error is not None:
            raise self._error

    def publish(self, **fields: Any) -> bool:
        seq = self._seq
        self._seq += 1
        if self._stop.is_set() or self._error is not None:
            return False
        stamp = time.time_ns()
        item = {
            "seq": seq, "received_wall_ns": stamp, "source_wall_ns": stamp,
            "source": "t2_gmc_multimodal_rt", "control_source": CONTROL_SOURCE_HUMAN,
            "model": self._model,
            **fields,
        }
        try:
            if item["model"] is not None:
                item["model"] = copy.deepcopy(item["model"])
            for name in (
                "robot_state", "normalized_action", "dof_target_control",
                "action_control", "motion_token",
            ):
                value = item[name]
                if callable(getattr(value, "detach", None)):
                    value = value.detach().cpu().numpy()
                item[name] = np.asarray(value, dtype=np.float32).reshape(-1).copy()
            input_names = [name for name in ("motion_cmd", "smpl_input") if name in item]
            if len(input_names) > 1:
                raise ValueError("policy telemetry accepts at most one policy input")
            for name in input_names:
                value = item[name]
                if callable(getattr(value, "detach", None)):
                    value = value.detach().cpu().numpy()
                item[name] = np.asarray(value, dtype=np.float32).reshape(-1).copy()
            if item.get("consumed_reference") is not None:
                item["consumed_reference"] = copy.deepcopy(item["consumed_reference"])
            self._queue.put_nowait(item)
            return True
        except (queue.Full, ValueError, TypeError, KeyError):
            self.dropped += 1
            if self.dropped == 1 or self.dropped % 100 == 0:
                logging.getLogger(__name__).warning(
                    "Policy telemetry dropped %s frames; control continues",
                    self.dropped,
                )
            return False

    def _send(self) -> None:
        socket = zmq.Context.instance().socket(zmq.PUB)
        socket.setsockopt(zmq.SNDHWM, 256)
        socket.setsockopt(zmq.LINGER, 0)
        try:
            socket.bind(self._endpoint)
            self._ready.set()
            while not self._stop.is_set():
                try:
                    item = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                socket.send_multipart(
                    [b"t2.policy", encode_policy(**item)], flags=zmq.NOBLOCK
                )
        except Exception as error:
            self._error = error
            logging.getLogger(__name__).exception("Policy collection telemetry stopped")
        finally:
            self._ready.set()
            socket.close(linger=0)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
