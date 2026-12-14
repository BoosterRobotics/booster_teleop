#!/usr/bin/env python3
"""Extract a direct T2 motion-token decoder from the multimodal controller ONNX."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from google.protobuf.message import DecodeError
import onnx
from onnx import StringStringEntryProto, TensorProto, helper


TOKEN_DIM = 64
ROBOT_STATE_DIM = 990
ACTION_DIM = 31
TARGET_RUNTIME_MAX_IR_VERSION = 10


def _shape(value_info: onnx.ValueInfoProto) -> list[int | str]:
    return [dim.dim_value or dim.dim_param for dim in value_info.type.tensor_type.shape.dim]


def validate_decoder_pair(decoder: str | Path, source: str | Path) -> None:
    decoder_path = Path(decoder).expanduser().resolve()
    source_path = Path(source).expanduser().resolve()
    decoder_model = onnx.load(str(decoder_path), load_external_data=False)
    inputs = {value.name: _shape(value) for value in decoder_model.graph.input}
    outputs = {value.name: _shape(value) for value in decoder_model.graph.output}
    if inputs != {
        "motion_token": ["batch", TOKEN_DIM],
        "robot_state": ["batch", ROBOT_STATE_DIM],
    }:
        raise ValueError(f"invalid direct decoder inputs in {decoder_path}: {inputs}")
    if outputs != {"output": ["batch", ACTION_DIM]}:
        raise ValueError(f"invalid direct decoder outputs in {decoder_path}: {outputs}")
    decoder_metadata = {item.key: item.value for item in decoder_model.metadata_props}
    if decoder_metadata.get("source_sha256") != hashlib.sha256(source_path.read_bytes()).hexdigest():
        raise ValueError("direct decoder was generated from a different controller")
    recorded_source = decoder_metadata.get("source_model")
    if recorded_source and Path(recorded_source).name != source_path.name:
        raise ValueError("direct decoder source does not match selected controller")
    if decoder_metadata.get("source_kind") != "multimodal":
        raise ValueError("Expected a multimodal controller decoder")


def export_decoder(
    source: str | Path,
    destination: str | Path,
) -> Path:
    source_path = Path(source).expanduser().resolve()
    destination_path = Path(destination).expanduser().resolve()
    model = onnx.load(str(source_path), load_external_data=False)
    input_names = {value.name for value in model.graph.input}
    if input_names != {"mode", "robot_input", "smpl_input", "robot_state"}:
        raise ValueError("Expected the 261120 multimodal controller inputs")
    action_outputs = [node for node in model.graph.output if node.name == "actions"]
    if len(action_outputs) != 1 or _shape(action_outputs[0])[-1] != ACTION_DIM:
        raise ValueError("source ONNX must expose exactly one 31D action output")
    action_name = action_outputs[0].name
    state_input = next((value for value in model.graph.input if value.name == "robot_state"), None)
    if (
        state_input is None
        or len(_shape(state_input)) != 2
        or _shape(state_input)[-1] != ROBOT_STATE_DIM
    ):
        raise ValueError("source ONNX must have robot_state[..., 990] input")
    from booster_deploy.data_collection.policy import decoder_boundary
    _, internal_token = decoder_boundary(model)

    needed = {action_name}
    kept_reversed: list[onnx.NodeProto] = []
    for node in reversed(model.graph.node):
        if any(name in needed for name in node.output):
            kept_reversed.append(node)
            needed.update(name for name in node.input if name and name != internal_token)
    kept_nodes = list(reversed(kept_reversed))
    concat_nodes = [
        node for node in kept_nodes if node.op_type == "Concat" and "robot_state" in node.input
    ]
    if len(concat_nodes) != 1:
        raise ValueError("could not identify the decoder input Concat node")
    concat = concat_nodes[0]
    token_position = next(
        (index for index, name in enumerate(concat.input) if name == internal_token), None
    )
    if token_position is None:
        raise ValueError("decoder Concat boundary changed while extracting graph")
    concat.input[token_position] = "motion_token"
    for node in kept_nodes:
        for index, name in enumerate(node.output):
            if name == action_name:
                node.output[index] = "output"

    token_info = helper.make_tensor_value_info(
        "motion_token", TensorProto.FLOAT, ["batch", TOKEN_DIM]
    )
    state_info = helper.make_tensor_value_info(
        "robot_state", TensorProto.FLOAT, ["batch", ROBOT_STATE_DIM]
    )
    action_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", ACTION_DIM])
    used_initializers = {name for node in kept_nodes for name in node.input}
    initializers = [item for item in model.graph.initializer if item.name in used_initializers]
    graph = helper.make_graph(
        kept_nodes,
        "t2_motion_token_decoder",
        [token_info, state_info],
        [action_info],
        initializer=initializers,
    )
    graph.doc_string = "motion_token[64] + robot_state[990] -> output[31]"
    exported = helper.make_model(
        graph, producer_name="booster-teleoperation", opset_imports=model.opset_import
    )
    exported.ir_version = min(model.ir_version, TARGET_RUNTIME_MAX_IR_VERSION)
    metadata = [
        StringStringEntryProto(key="source_model", value=str(source_path)),
        StringStringEntryProto(key="source_sha256", value=hashlib.sha256(source_path.read_bytes()).hexdigest()),
        StringStringEntryProto(key="source_kind", value="multimodal"),
        StringStringEntryProto(key="motion_token_dim", value=str(TOKEN_DIM)),
        StringStringEntryProto(key="robot_state_dim", value=str(ROBOT_STATE_DIM)),
        StringStringEntryProto(key="action_dim", value=str(ACTION_DIM)),
        StringStringEntryProto(key="removed_internal_input", value=internal_token),
    ]
    exported.metadata_props.extend(metadata)
    onnx.checker.check_model(exported)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination_path.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        onnx.save(exported, str(temporary))
        validate_decoder_pair(temporary, source_path)
        verify_multimodal_decoder(source_path, temporary)
        os.replace(temporary, destination_path)
    finally:
        temporary.unlink(missing_ok=True)
    return destination_path


def verify_multimodal_decoder(source: Path, decoder: Path) -> None:
    """Check that either encoder's recorded token reproduces the native action."""
    import numpy as np
    import onnxruntime as ort
    from booster_deploy.data_collection.policy import model_with_motion_token

    providers = ["CPUExecutionProvider"]
    full = ort.InferenceSession(model_with_motion_token(str(source)), providers=providers)
    direct = ort.InferenceSession(str(decoder), providers=providers)
    rng = np.random.default_rng(261120)
    for mode in (0, 1):
        feeds = {name: rng.standard_normal((1, width)).astype(np.float32)
                 for name, width in (("robot_input", 680), ("smpl_input", 900), ("robot_state", 990))}
        feeds["mode"] = np.asarray(mode, dtype=np.int64)
        actions, token = full.run(["actions", "motion_token"], feeds)
        rebuilt, = direct.run(["output"], {"motion_token": token, "robot_state": feeds["robot_state"]})
        np.testing.assert_allclose(rebuilt, actions, rtol=1e-5, atol=1e-5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="full T2 multimodal ONNX model")
    parser.add_argument("--output", required=True, help="direct decoder ONNX output")
    parser.add_argument("--ensure", action="store_true", help="Reuse a matching generated decoder")
    args = parser.parse_args()
    if args.ensure and Path(args.output).is_file():
        try:
            validate_decoder_pair(args.output, args.source)
        except (OSError, ValueError, DecodeError):
            pass
        else:
            return
    path = export_decoder(args.source, args.output)
    print(f"[T2 VLA decoder] wrote {path}")
    print("  inputs: motion_token[batch,64], robot_state[batch,990]")
    print("  outputs: output[batch,31]")


if __name__ == "__main__":
    main()
