# GR00T 真机部署

```bash
# GPU host, in isaac-gr00t-booster
T2_GR00T_MODEL="$CHECKPOINT_DIR" T2_WEB_CONTROL_TOKEN="$TOKEN" \
  bash scripts/deployment/start_t2_motion_token.sh "$ROBOT_IP" "$TASK_INSTRUCTION"

# Robot, in booster_whole_body_teleoperation
T2_WEB_CONTROL_TOKEN="$TOKEN" bash scripts/start_t2_gr00t_robot.sh "$HOST_WIRED_IP"
```

`HOST_WIRED_IP` 填 GPU 上位机有线网卡地址。机器人在 5560 发布观测，从 5562 接收 token。在上位机 8090 页面选择 multimodal 261120，点击启动部署，确认相机和 token 正常，再进入 Tracking。Y 暂停或恢复，B 返回 Walking。

启动脚本按需把共享 decoder 提取到 `artifacts/t2_motion_token_decoders/`，并校验源模型。GR00T checkpoint 需要按 261120 的 token 训练；仅维度相同无法确认旧 checkpoint 兼容。机器人端设置 `T2_VLA_PICO_INTERVENTION=1` 可启用 PICO 接管。上位机通过 `T2_VLA_RECORD=auto|0|1` 控制录制。
