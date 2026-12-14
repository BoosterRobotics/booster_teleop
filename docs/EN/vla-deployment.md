# GR00T deployment

```bash
# GPU host, in isaac-gr00t-booster
T2_GR00T_MODEL="$CHECKPOINT_DIR" T2_WEB_CONTROL_TOKEN="$TOKEN" \
  bash scripts/deployment/start_t2_motion_token.sh "$ROBOT_IP" "$TASK_INSTRUCTION"

# Robot, in booster_whole_body_teleoperation
T2_WEB_CONTROL_TOKEN="$TOKEN" bash scripts/start_t2_gr00t_robot.sh "$HOST_WIRED_IP"
```

Use the wired IPv4 address of the GPU host. Both applications share the host console on port 8090. Select multimodal 261120 and start deployment. The robot publishes observations on 5560 and receives token chunks on 5562. Check the cameras and token stream before entering Tracking. Y pauses or resumes execution and B returns to Walking.

The launcher extracts the shared decoder on demand under `artifacts/t2_motion_token_decoders/`. The GR00T policy must predict tokens from the selected controller. Matching token widths alone cannot establish compatibility. Set `T2_VLA_PICO_INTERVENTION=1` on the robot for PICO takeover. The host launcher controls recording with `T2_VLA_RECORD=auto|0|1`.
