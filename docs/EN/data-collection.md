## T2 data collection and GR00T deployment

| Workflow | Controller | Input |
| --- | --- | --- |
| PICO collection | `t2_gmc_multimodal_rt`, multimodal 261120 | SMPL, 900 values |
| Noitom collection | `t2_gmc_multimodal_rt`, multimodal 261120 | Retargeted robot reference, 680 values |
| GR00T deployment | Decoder generated from the same 261120 ONNX | 64D motion token and 990D robot state |

Install the collector environment on the Linux host, then run:

```bash
bash scripts/install_env.sh --role collector
bash scripts/start_t2_data_collection_oneclick.sh --robot-ip "$ROBOT_IP" --input-source pico --task-prompt "Pick up the cup"
```

For Noitom use `--input-source mocap --mocap-server-ip "$MOCAP_IP"`. The launcher starts the robot controller and bridge with 261120, then opens the host collection page on port 8090 and an SSH shell in the robot checkout. Use the controller for teleoperation and click **Start** on the collection page once the streams are live.

For PICO recording, hold **Left Grip** and press **A** to start or stop and save, **B** to discard, or **X / Y** to select the previous or next task between episodes. One-click PICO collection detects the onboard Revo2 or EG2 driver automatically. Use `--hand-type revo2` or `--hand-type eg2` to select it explicitly.

For EG2, the collection bridge samples `open_len_act` from `/hand_left/state` and `/hand_right/state` at up to 50 Hz. The measured opening is stored in `observation.gripper_left.position` and `observation.gripper_right.position`. Use `telemetry.gripper_left_state_position_valid` and `telemetry.gripper_right_state_position_valid` to identify valid samples.

The standalone exporter uses `~/.venvs/booster_data_collection` by default. Set `BOOSTER_DATA_ENV` to reuse an existing collector environment or to use a custom path.

Connect PICO directly to the robot IP in XRoboToolkit. On the robot, use the onboard environment installed by `scripts/install_env.sh --role onboard`. The host connects over SSH and starts the bridge and exporter. Episodes go under `data/` by default. Use `--dataset-name` and `--output-root` to choose the destination. The stream includes camera frames, body state, executed targets, motion tokens and hand feedback. Stop and save the episode before ending the session.

During live collection, use the right stick on PICO or the robot controller for Noitom to turn and tilt the head. Releasing the stick holds the view. The head centers when entering tracking or returning to Walking. If the stick is already deflected when tracking starts, release it before moving the head.
