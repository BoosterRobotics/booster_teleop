# Booster Teleoperation

[English](README.md) | 简体中文

本仓库提供Booster T2 全身遥操，支持使用 PICO 或 Noitom 动捕服进行仿真和真机遥操。

# 注意事项[重要!!!]
1. 真机部署前,机器人需要确保切换到步态模式, 保持稳定站立
2. 确保网络环境良好, 机器人与动捕设备（PICO/动捕服）设备延迟在10ms以内, 最好在5ms以内, 无线干扰大的情况下使用有线连接
3. 使用稳定 release 版本：系统版本高于`JetPack 7.2-V1.2`，Booster 固件版本 **高于 `1.8.4`**。板载安装和遥操启动时会自动校验固件。可执行以下命令手动查看：

    ```bash
    cat /opt/booster/version.txt
    cat /etc/image-version
    ```
4. PICO校准: 请确保正确将体感追踪器佩戴在**双脚脚踝前侧**，并且避免衣物遮挡追踪器, 建议全程**提起裤脚或拉平褶皱**, 双脚并拢, 确保环境中**没有光斑干扰**
5. ⭐ **<span style="color: #b91c1c;">本项目提供了独立APP，可实现PICO端的一键部署，极大简化适配流程。获取及使用方式见文档</span>**
[PICO遥操作SOP（APK版本） 中文](docs/ZH/PICO遥操作SOP（APK版本）中文.md)

# T2 模型说明

模型位于 `booster_deploy/assets/models/`。请按任务选择模型和输入路径：残差策略把模型输出叠加到重定向参考位姿，多模态策略叠加到固定默认位姿，二者不能直接互换文件。

| 模型版本 | 动作基准 | 策略输入 | 对应任务 |
| --- | --- | --- | --- |
| BoosterTeleop-residual-261010 | `command` | `retarget` | `t2_gmc_rt` |
| BoosterTeleop-multimodal-261120 | `default` | `retarget`和`smpl` | `t2_gmc_multimodal_rt` |

此版本将M0-1010(对应模型文件 `model_gmc_release_1010.onnx`)重命名成BoosterTeleop-residual-261010。

多模态模型在一个 ONNX 中包含两个编码器与共享动作解码器，仅执行所选编码器。Noitom 输入时 仅支持 `retarget`。

# 环境配置
本项目使用uv与配套脚本执行在板载机与上位机的一键安装, 需要保证网络环境良好:
```bash
cd $PATH_TO_THIS_PROJECT
bash scripts/install_env.sh
```
按提示选择安装角色：**Host** 安装 x86_64 上位机遥操与仿真环境；**Onboard** 安装 AArch64 板载环境。
板载环境已安装时，可运行 `bash scripts/install_env.sh --role onboard --yes --check-only`，
检查本地环境并运行诊断，不安装软件包，也不启动机器人控制。

# PICO 遥操使用
在完成环境配置后，继续下面的操作, 务必先在仿真中完成测试, 再启动真机实验;

## PICO 的配置
- 准备好PICO硬件: 头显, 两个控制手柄, 两个追踪器, 并与**机器人连接至相同的WIFI**;
- [PICO 软件安装](docs/ZH/PICO软件安装.md)
- [PICO 的校准与连接](docs/ZH/PICO的校准与连接.md)

## PICO 的连接
```bash
ssh booster@IP
```
在板载机中进入项目文件夹
```bash
cd ~/booster_whole_body_teleoperation
```
在终端中运行`env_set.sh`，依次选择Onboard，再选择 PICO 
```bash
source scripts/env_set.sh
```
- 在PICO中打开XRoboToolKit应用, 点击Enter输入终端所在机器IP, 成功连接后配置勾选如下:

![XRoboToolKit APP 界面配置](docs/assets/xrobottookit_settings.png)

## 主入口选项

在**实际运行遥操的机器**上打开终端，进入仓库目录，不带参数运行：

```bash
bash scripts/teleop_tmux.sh
```

输入选项编号后按回车；直接按回车会使用方括号中的默认值，例如 `[1]`。脚本会按需跳过不适用的菜单，因此 `Step` 编号会随选择变化。

| 菜单 | 怎么选 |
| --- | --- |
| **运行位置**（`choose deployment machine`） | `1` 上位机（Linux x86_64），只运行仿真；`2` 机器人板载机（Linux AArch64），可运行仿真或真机。 |
| **输入设备**（`choose input source`） | `1` Noitom 动捕服（`Mocap`）；`2` PICO。离线时按录制来源选择，而不是按当前连接的设备选择。 |
| **运行模式**（`choose deployment mode`） | `1` 仿真（`Simulation`），先验证重定向；`2` 真机（`Real robot`），仿真验证通过、机器人进入步态模式并稳定站立后再选。上位机自动使用仿真。 |
| **输入时间线**（`choose input timeline`） | `1` 在线（`Online`），读取设备实时数据；`2` 离线（`Offline`），回放已有录制，无需连接动捕设备。 |
| **策略输入方式** | PICO 可选择 `1` 人体 SMPL 或 `2` 机器人重定向；Noitom 固定使用重定向。 |
| **策略任务** | 在输入方式之后选择兼容任务：重定向可选残差或多模态策略；SMPL 仅提供多模态策略。 |
| **轨迹录制**（`traj recording for this session`） | PICO 在线或 Noitom 板载在线时显示。`1` 关闭（默认）；`2` 开启。见下方的[数据录制与回放说明](#数据录制与回放)。 |
| **手部控制** | 是否启用末端控制及模型：`1` 开启，`2` 关闭。 |
| **PICO 末端执行器** | `1` Revo2 灵巧手；`2` EG2 夹爪。 |

- **离线回放**：启动时不询问文件路径。默认按修改时间选取最新的兼容录制：PICO 使用 `logs/pico_raw/` 下的原始 `.npz`，Noitom 使用 `logs/mocap_raw/` 下的 PN-Link `.bvh`。没有兼容录制时会报错；可加 `--recording PATH` 指定与所选设备匹配的文件。
- **Noitom 在线**：如果没有预先配置 IP，后续还会询问 `Mocap local IP`（当前运行机器上连接动捕服网络的网卡 IP）和 `Mocap server IP`（动捕服配置的 IP）。

## 启动仿真
在板载机中启动仿真
```bash
bash scripts/teleop_tmux.sh onboard pico sim
```
在上位机中启动仿真
```bash
bash scripts/teleop_tmux.sh host pico sim
```
终端会给出 dashboard 链接，在同页检查人体、重定向和仿真视图, 右上角可切换中英文界面。
使用 `--close-ui` 时沿用独立 viewer 和终端/tmux 路径。

![dashboard 界面示例](docs/assets/teleop_dashboard.png)


## 启动真机
和仿真步骤相同, SSH连接板载机终端, 确保机器人处于**步态模式**:
```bash
bash scripts/teleop_tmux.sh onboard pico real
```
视图中包含原始PICO传输的人体骨骼, T2的重定向

先检查T2重定向是否正确, 尤其是手臂是否正确,  然后按`A`启动真机部署;

**状态机说明** 
- PICO按键与T2遥控器按键相同
- A 从行走步态进入实时遥操
- B 退出遥操进入行走步态
- Y 在遥操过程中暂停在最后的动作, 再次按则继续
- X 使用重定向时, 步态模式下可以重置重定向
- 长按 **B+X** 一秒请求关闭遥操，仍需通过现有机器人模式安全确认。

# Noitom 动捕服遥操使用

## 动捕服的网络配置
- 参考[网络配置教程](https://support.noitom.com.cn/s/customer-manual/doc/572r57uc6ywn572u5lio6le5o6l5oyh5y2x-c9RAj5ZW4g) 或 [网络配置核心概念](docs/ZH/动捕服网络配置核心.md), 完成后在终端ping动捕服IP, 检查是否连通;
- 执行动捕服校准操作, 见 [NOITOM动捕服校准](docs/ZH/NOITOM动捕服校准.md)
```bash
source scripts/env_set.sh
```
按提示进行设置填写IP
- **Mocap local IP** 为 **上位机或板载机IP**
- **Mocap server IP** 为 **配置的动捕服IP**
```bash
python scripts/calibrate.py --viser
```

## 启动仿真
```bash
bash scripts/teleop_tmux.sh onboard mocap sim
```
与 PICO 步骤相同，在上位机配置只需将 onboard 改为 host；默认在 dashboard 同页检查各视图，机器人重定向包括灵巧手，需要同步检查。

## 启动真机
```bash
bash scripts/teleop_tmux.sh onboard mocap real
```
检查重定向是否正确, 然后按`A`启动真机部署;

# 数据录制与回放

## 在线录制

在主入口开启 `traj` 录制（或传入 `--record on`）。开启后不会自动录制：

- **PICO**：用 **PICO 控制器**，按住左右扳机并按 `X` 开始, 再次按 `X` 后停止并保存；长按不会重复切换。`Y` 始终用于暂停/恢复，即使两个夹爪均闭合。原始 NPZ 默认写入 `logs/pico_raw/`。
- **Noitom**：用**机器人遥控器**，按住 `LT` 和 `RT`，按 `X` 开始、按 `Y` 停止并保存。原始 PN-Link BVH 默认写入 `logs/mocap_raw/`。

可用 `--record-dir DIR` 修改输出目录。

## 离线回放与诊断

在仿真中可重放 PICO 原始 NPZ 片段或 Noitom BVH 片段，无需连接实时输入设备。
将下面的示例路径换成实际文件：

```bash
bash scripts/teleop_tmux.sh host pico sim --replay offline --recording /path/to/clip.npz
bash scripts/teleop_tmux.sh host mocap sim --replay offline --recording /path/to/clip.bvh
```

省略 `--recording` 时，启动器从 `logs/pico_raw`（PICO）或 `logs/mocap_raw`（Noitom）
选取最新的兼容片段。用 `--dry-run` 可仅打印命令，不启动 tmux，也不访问硬件。

# 遥操数采

数采是遥操的可选扩展，沿用上述设备连接、校准、重定向和状态机。
一键脚本通过 SSH 启动机器人端 multimodal 261120 控制和数据 bridge，随后自动打开
上位机数采页 `http://127.0.0.1:8090/`。默认只启动数采页所需的服务。
独立的 **T2 Robot Shell** 会进入机器人项目目录，并显示查看 tmux 日志的命令。

开始数采前，先按输入设备完成对应的遥操配置与校准：

- [PICO 配置、软件安装与校准连接](#pico-的配置)
- [Noitom 动捕服网络配置与校准](#动捕服的网络配置)

数采期间有两套**互相独立**的状态机：机器人遥操状态和 exporter 的 episode 录制状态。

```text
机器人：行走 ── A ──→ 遥操 ── Y ──→ 暂停 ── Y ──→ 遥操 ── B ──→ 行走
录制：  READY/IDLE ──开始──→ RECORDING ──停止并保存──→ READY/IDLE
                                  └──丢弃──→ READY/IDLE
```

用 PICO 手柄或 Noitom 的机器人遥控器 **A / Y / B** 进入遥操、暂停或恢复、返回行走。使用重定向输入时，可在 Walking 中按 **X** 复位重定向。
在 8090 数采页用 episode 按钮开始、保存或丢弃录制。结束时先按 **B** 返回 Walking，
再点击 **Stop robot teleop**。上位机保存当前数据，机器人通过 SSH 执行正常停机流程。

## 安装数采环境

首次使用时，在机器人和上位机各自的项目根目录执行对应的命令。

在 T2 板载机（Linux AArch64）上准备 Onboard 遥操环境。机器人需已安装 Booster ROS 2 接口。

```bash
bash scripts/install_env.sh --role onboard --yes
```

在 Linux x86_64 桌面上位机安装 Collector 环境。安装脚本会创建 Python 3.12 虚拟环境、
同步 `requirements-data-collection.txt` 中的依赖并检查 exporter。

```bash
bash scripts/install_env.sh --role collector --yes
```

默认路径为 `~/.venvs/booster_data_collection`。使用自定义路径时，安装前设置并导出
`BOOSTER_DATA_ENV`，启动数采时使用同一变量。可在上位机运行
`bash scripts/data_collection/check_env.sh` 复查环境。下面的 PICO 和 Noitom 数采命令均在上位机运行。

## PICO 数采

```bash
bash scripts/start_t2_data_collection_oneclick.sh \
  --robot-ip 192.168.10.102 --input-source pico \
  --task-prompt "拿起桌上的杯子"
```

## Noitom 动捕服数采

```bash
bash scripts/start_t2_data_collection_oneclick.sh \
  --robot-ip 192.168.10.102 --input-source mocap \
  --mocap-server-ip 192.168.10.199 \
  --task-prompt "拿起桌上的杯子"
```

将示例地址替换为机器人 IP 和动捕服 PN-Link 服务端 IP。动捕服使用独立网卡时，
可用 `--mocap-local-ip` 指定机器人用于收包的网卡地址。一键入口通过 SSH 同步代码。
如果机器人上已有预期版本，可加 `--no-sync`。

## 部署、监控与录制

1. 一键命令会自动打开 `http://127.0.0.1:8090/`。PICO 和 Noitom 都使用
   `t2_gmc_multimodal_rt`，输入分别是 900 维 SMPL 和 680 维重定向后的机器人参考。
   若需原来的网页选模和遥操看板，在一键命令前加 `BOOSTER_MODEL_SELECTION=web`，
   再在 **部署模型** 中选择 **BoosterTeleop multimodal 261120** 并点击 **启动部署**。
2. 检查相机、本体状态和策略数据流，用 **A** 进入遥操。PICO 用 PICO 手柄右摇杆，Noitom 用
   机器人遥控器右摇杆控制头部转向和俯仰。松开摇杆后保持当前角度，进入遥操和退出到 Walking 时回正。
3. 查看 **Left end effector** 和 **Right end effector** 的命令、反馈和位置偏差。
   EG2 数采以 50 Hz 为上限发布指令和采样 ROS 反馈。EG2 的默认报警阈值是 100 开度单位
   （0–1000 开度范围的 10%），Revo2 按偏差最大的关节计算，默认阈值是 0.2 rad。
   连续超限 0.5 秒会显示 **HIGH ERROR**，缺包或数据过期也会显示对应状态。
   可在上位机设置 `BOOSTER_EG2_MAX_POSITION_ERROR` 或 `BOOSTER_REVO2_MAX_POSITION_ERROR` 调整阈值。
4. 用 **Start** 开始 episode，结束时用 **Stop and save** 保存或 **Discard** 丢弃。
   PICO 数采也可用以下手柄快捷键。松开左握把后，**A / Y / B / X** 恢复上文的遥操操作。

   | PICO 录制快捷键 | 操作 |
   | --- | --- |
   | **左握把 + A** | 开始录制，或停止并保存当前 episode |
   | **左握把 + B** | 丢弃当前 episode |
   | **左握把 + X / Y** | 在两段录制之间切换到上一个 / 下一个任务 |

   可用 `--task-file` 提供任务列表。需要同时保存重定向前的 PICO 骨架和控制器输入时，
   在录制前勾选 **Record pre-retarget PICO stream (next episode)**。

一键 PICO 数采默认检测机器人端的 Revo2 或 EG2 驱动，并将检测结果用于控制和录制。
可用 `--hand-type revo2` 或 `--hand-type eg2` 手动指定。Noitom 默认使用 Revo2。
数据以 LeRobot v3 格式写入 `data/<dataset-name>/`，可通过 `--dataset-name` 和
`--output-root` 指定目录。每个 episode 包含相机视频、本体状态、执行目标、motion token
和末端反馈。`meta/episode_outcomes.jsonl` 的 `models` 字段记录模型及其 ONNX 路径。

其他设置见 [遥操数采](docs/ZH/上位机数采.md) 和
[LeRobot v3.0 转 v2.1 转换脚本](scripts/data_collection/convert_lerobot_v3_to_v21.py)。

# GR00T VLA 部署

GR00T 服务端和 GPU 上位机控制台使用配套的
[isaac-gr00t-booster](https://gitee.com/booster_robotics/isaac-gr00t-booster) 仓库。
先按该仓库的说明准备 GPU 环境和用 multimodal 261120 motion token 训练的 checkpoint。
机器人端 decoder 使用 64 维 motion token 和 990 维机器人状态。部署使用 261120 的 direct decoder，
checkpoint 需要使用同一套 token 表示，即使旧模型的 token 维度相同。

VLA 需要先启动 GPU 服务端，再启动机器人端；只启动服务端不会产生机器人动作。

第 1 步前，先用网线连接上位机和机器人。在上位机运行 `ip -br -4 addr`，
记下有线网卡的 IPv4 地址（不要用 Wi-Fi、回环或 Tailscale 地址）；第 3 步将它作为 `SERVER_IP`。

以下命令中的 `<...>` 均为占位示例，执行前替换为实际值：`<gr00t_repo>` 和 `<teleop_repo>`
为当前机器上的仓库绝对路径，`<checkpoint_dir>` 为本地 GR00T checkpoint 目录，
`<robot_ip>` / `<host_wired_ip>` 分别为机器人 IP / 上位机有线 IPv4，
`<task_instruction>` 为任务指令，`<web_control_token>` 为两端共用的长随机密钥。

## 1. 安装机器人端环境

```bash
cd "<teleop_repo>"
bash scripts/install_env.sh --role onboard --yes
```

## 2. 启动 GR00T 服务端

在 GPU 上位机使用配套仓库的一键脚本，通过 tmux 启动 GR00T policy server 和 T2 adapter。
如果需要在这台上位机录制，先在遥操仓库安装 Collector 环境。

```bash
cd "<teleop_repo>"
bash scripts/install_env.sh --role collector --yes
```

```bash
cd "<gr00t_repo>"
T2_TELEOP_ROOT="<teleop_repo>" \
BOOSTER_DATA_ENV="${BOOSTER_DATA_ENV:-$HOME/.venvs/booster_data_collection}" \
T2_WEB_CONTROL_TOKEN="<web_control_token>" \
T2_GR00T_MODEL="<checkpoint_dir>" \
  bash scripts/deployment/start_t2_motion_token.sh \
    "<robot_ip>" "<task_instruction>"
```

入口自动检测运行平台：T2 Thor 板端默认只部署，不启动 exporter，也不要求数采虚拟环境；
其他上位机默认自动启动 exporter。两种模式共用 `8090` 端口。
可设 `T2_VLA_RECORD=0` 强制只部署，或设 `T2_VLA_RECORD=1` 开启录制。

机器人启动脚本通过板端 ROS 驱动的订阅自动识别末端执行器。请在 GR00T 服务端为 checkpoint 选择对应的 embodiment。

| 检测到的末端执行器 | GR00T 服务端 `T2_GR00T_EMBODIMENT` |
| --- | --- |
| Revo2 | `NEW_EMBODIMENT`（默认） |
| EG2 | `BOOSTER_T2_MOTION_TOKEN_EG2` |

机器人启动脚本默认使用 `BOOSTER_HAND_TYPE=auto`，也可设为 `revo2` 或 `eg2` 覆盖检测结果。
EG2 需要板端的 `eg5cd1_interfaces` ROS overlay。机器人启动脚本会加载该环境，
并默认转发 `/hand_left/state` 和 `/hand_right/state` 的实测开度。EG2 策略每帧每侧
输出一个开度值，范围为 0–1000。请使用 T2 adapter 支持 EG2 的 GR00T 版本。

## 3. 启动机器人端

在机器人端执行，参数使用准备阶段记下的上位机有线网卡 IPv4。
第 2 步的 VLA 启动入口会自动启动上位机的统一控制台，Thor 上使用推理进程自带的轻量网页。
机器人端启动后会连接该控制台并等待选模：

```bash
cd "<teleop_repo>"
SERVER_IP="<host_wired_ip>"
T2_WEB_CONTROL_TOKEN="<web_control_token>" \
  bash scripts/start_t2_gr00t_robot.sh "$SERVER_IP"
```

在上位机控制台（`8090`）的 **部署模型** 下拉框选择 **BoosterTeleop multimodal 261120**，点击 **启动部署**。
脚本会将配套 decoder 提取至 `artifacts/t2_motion_token_decoders/`，每次重新部署前校验与源 ONNX 的匹配关系。自动化部署显式设置
`T2_GR00T_CONTROLLER_ONNX` 时跳过选模；此时上位机也设置 `T2_MODEL_SELECTION=off`。

启动后先检查状态、视频、token 和 decoder，再按 Portal 提示进入 `Tracking`。
`Y` 暂停/恢复，`B` 返回 `Walking`；VLA 手部输出默认开启，腕部相机默认转发。

## 4. 打开 VLA 网页

遥操、数采和 VLA 只使用上位机统一控制台。在能访问上位机的电脑浏览器中打开
以下地址，将占位符替换为上位机有线网卡 IPv4（不是机器人 IP）：

```text
http://<host_wired_ip>:8090
```

- **监控：**查看头部/左右腕部相机、状态和相机帧率、推理频率/延迟，以及当前 token 的 revision 和帧索引。开启录制时，控制台也显示末端执行器的位置偏差。
- **修改指令：**编辑任务 prompt 并提交，下一次推理使用新指令。切换任务前先暂停 VLA，确认新指令后再恢复。
- **机器人状态机：**`Walking` 返回行走模式；`Start VLA / Tracking` 进入 Tracking；
  `Pause VLA` / `Resume VLA` 暂停/恢复；`Shutdown robot deployment` 先返回 Walking，
  再退出机器人端部署进程，不会关闭 GPU 服务端。

使用机器人按钮时，第 2、3 步的 `T2_WEB_CONTROL_TOKEN` 必须替换为**两端相同的长随机密钥**，
并确保 GPU 上位机可以访问机器人控制端口 `5566`。不设置 token 仍可监控和修改 prompt，
但机器人状态机控制禁用。

开启录制时用 `T2_VLA_RECORD_WEB_PORT`，仅部署时用 `T2_VLA_WEB_PORT` 修改统一网页端口；机器人 `T2_CONSOLE_URL` 需同步设置。
GPU adapter 的 `8091` 仅作内部 API，浏览器不需要打开；不要设置 `T2_VLA_WEB_MONITOR=0`，否则会同时关闭 API。
网页仅限可信局域网使用：共享 token 鉴权的是 GPU 到机器人的控制命令，不是浏览器访问。
进入 Tracking 前确认吊装、防坠、实体急停已就位；网页暂停/退出按钮不能替代实体急停。

机器人端设置 `T2_VLA_PICO_INTERVENTION=1` 可启用 PICO 接管。开启录制时，exporter 在
端口 `5567` 接收机器人 episode 事件，并为每个样本记录控制来源。

更多通信结构和可选参数见 [VLA 部署说明](docs/ZH/VLA部署.md)。

# 致谢

本项目的实现参考以下优秀的开源项目:

- **[GMR (General Motion Retargeting)](https://github.com/YanjieZe/GMR)** —— 采用 **MIT License**。
- **[somehand](https://github.com/BotRunner64/somehand)** —— 采用 **Apache 2.0 License**。
- **[XR-Robotics / XRoboToolkit](https://github.com/XR-Robotics)** —— 采用 **MIT License**。
- **[pnmocap/mocapapi_python](https://github.com/pnmocap/mocapapi_python)** —— 采用 **MIT License**。
- **[NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)** —— 采用 **Apache 2.0 License**。
