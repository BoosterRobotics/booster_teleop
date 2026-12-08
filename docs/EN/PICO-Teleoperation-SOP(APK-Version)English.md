# PICO Teleoperation SOP \(APK Version\) English

## Safety Instructions \(Must Read Before Operation\)

1. **This process relies on the T2 robot\. **Deployment will switch the whole\-body locomotion controller; if the gait configuration changes \(during machine debugging\) **you must hold the robot steady and restart the motion controller **before pressing Start \(the APP will block the operation and prompt accordingly\)\.

2. Before deployment/startup, the robot must have been switched to **gait mode **and be standing stably\.

3. The network latency between the robot and the head\-mounted display shall **be \< 10 ms\(recommended: \< 5 ms\)**; use wired direct connection when wireless interference is significant \(see §5\.3\)\.

4. The PICO ankle Tracker must be worn on **the front of the ankle**, and avoid being covered by clothing; tidy up your trouser hems, calibrate with your feet together, and avoid light spot interference in the environment\.

5. When exiting teleoperation \(via the B button\), the dexterous hands will first close together without resistance and then retract to the parking position — **do not touch the dexterous hands with your hands at this time**\.

6. In case of any abnormality, press **Stop** \(or press Y on the left handle to pause\) immediately, and wait until the robot returns to Walking mode before handling it\.

7. **Be sure to set the safety boundary before starting the remote operation, and during the remote operation ****never ****exceed the safety boundary; alternatively, you can directly disable the safety boundary function in the developer settings under the premise of ensuring safety\.**

---

## Download

### PICO App

* [ ] [booster-teleop App](https://solution-file.booster.tech/uploads/booster-teleop-0.3.14-debug.apk)
---

## Pre\-operation Checklist \(Required for every operation\)

### Robot side

* [ ] The robot is powered on, stands stably, and is in **gait mode**\.

* [ ] Firmware version requirement: `cat /opt/booster/version.txt `≥ `7.2-V1.2`, `cat /etc/image-version `≥ `1.8.1.1`\.\(Version 1\.8\.1\.1 is the minimum requirement, and the firmware can be upgraded along with the update of release versions\)

* [ ] **Model field check**: `cat /opt/booster/robot_info.txt `the `Model: `line must match the actual configuration of the robot: for the dexterous hand version, it should be **`Booster T2 Hand`****, **and for the prosthetic hand version, it should be `Booster T2`\. **Note: For dexterous hand robots whose model was previously modified for whole\-body motion control, please revert it to ****`Booster T2 Hand `****and reflash the firmware, otherwise the dexterous hand will not be controllable\.**

* [ ] The robot and the head\-mounted display are on the same Wi\-Fi network, or connected via an Ethernet cable \(see §5\.3\)\.

### Headset side

* [ ] 已安装 APP（`https://solution-file.booster.tech/uploads/booster-teleop-0.3.14-debug.apk`）。

* [ ] The headset has sufficient battery; Wi\-Fi is connected and capable of communicating with the robot \(`ping the robot's IP`\)\.

* [ ] PICO calibration is valid: The Tracker is positioned on the front of the ankle, with no clothing obstruction and no dual\-calibration or light spot issues\.

|PICO tacker wearing example|||
|---|---|---|
|![img\_v3\_0217d\_7f549fe1\-7253\-4167\-964b\-701147095e9g\.jpg](../assets/sop_en/img_v3_0217d_7f549fe1-7253-4167-964b-701147095e9g.jpg)|![img\_v3\_0217d\_4e3b1209\-ead8\-450f\-817c\-e5693f3bb45g\.jpg](../assets/sop_en/img_v3_0217d_4e3b1209-ead8-450f-817c-e5693f3bb45g.jpg)|![img\_v3\_0217d\_1c3e1442\-0a72\-48e5\-a001\-c0e36936fd5g\.jpg](../assets/sop_en/img_v3_0217d_1c3e1442-0a72-48e5-a001-c0e36936fd5g.jpg)|

---

## Interface Overview

After launching the APP, you will enter the main panel interface, which consists of three sections from left to right:

|**Region**|**Content**|
|---|---|
|YOU \(Left\)|Self body tracking skeleton\. A blue skeleton is displayed under normal conditions; orange status text is displayed under abnormal conditions\.|
|ROBOTS Panel \(Medium\)|List of detected robots; switch to robot details card \(Deploy/Start/Stop/LAN DHCP\) upon selection|
|ROBOT \(Right\)|Robot model, which displays Retargeting poses in real time during operation|
|Top HUD|Current status \(HOLD, etc\.\), tracking status, frame rate, and power levels of six tracking sources \(Robot/Head/Lhand/Rhand/Lfoot/Rfoot\)|

![01\-discovery\-multi\-robots\.png](../assets/sop_en/01-discovery-multi-robots.png)



---

## Overview of the Operation Process

![pico\-teleoperation\-workflow\-en\.png](../assets/sop_en/pico-teleoperation-workflow-en.png)



---

## Detailed Operation Steps

### Open the APP and discover the robot

1. Put on your PICO device and launch the **Booster Teleop **app to access the see\-through panel interface\.

2. Wait for a few seconds, and the ROBOTS list will display the robots on the local area network \(duplicate entries are removed by serial number;`·sim `indicates a simulated robot\)\.

3. The top HUD status line should now be **"Select a robot to send tracking"**\(it is normal that no robot is selected\)\.

4. **Check whether there is positioning drift of Pico through the human skeleton on the left; the pose of the human skeleton should be consistent with the pose of the Pico wearer\. ****If they are inconsistent, do not select the robot, please exit and recalibrate\.**

![01\-discovery\-multi\-robots\.png](../assets/sop_en/01-discovery-multi-robots%201.png)

### Select Robot

1. Select the target robot in the list, and the panel will switch to the **SELECTED ROBOT details card**:

    - Robot Name / Control IP / Pose Link Status

    - Four status fields: **Mode** \(Walking, etc\.\) / **Teleop** \(stopped/running\) / **Code** \(whether the code is up to date\) / **Hands** \(Fixed fists / Actuated hands\)

    - 按钮：Deploy / Start / Stop / LAN DHCP

2. When first selected, the status field displays "…" and the status action shows "Checking the robot…", which will be automatically populated after a few seconds\.

3. When not deployed, the outdated LAN DHCP button displays **"LAN DHCP · Deploy first"**\(grayed out\), which is normal behavior\.

![09\-lan\-dhcp\-deploy\-first\.png](../assets/sop_en/09-lan-dhcp-deploy-first%201.png)

### Deploy

1. Click **Deploy **on the detail card\. The APP uploads the built\-in payload \(code \+ model \+ ARM64 dependencies\) to the robot via SSH/SFTP, and automatically sets up the environment and registers `booster-headset.service`\.

2. The status lines of the deployment process display the following in sequence:

    - "Deploying: connecting directly to robot…"

    - "Deploying: uploading bundled robot code…"

![02\-deploy\-uploading\.png](../assets/sop_en/02-deploy-uploading.png)

- "Deploying: installing robot environment\. \.\."\(Environment installation; an internet connection may be required to download dependencies for the first time\)

![03\-deploy\-installing\.png](../assets/sop_en/03-deploy-installing.png)

3. After deployment is complete \(for the T2 Hand machine\), the status line displays:**"Deployed\. Restart motion to activate full\-body walking\. " **Meanwhile, the four status fields change to: Walking \(green\) / Teleop stopped / Code is current \(green\) / Actuated hands, **and the Start button turns green and becomes available **— but at this point **do not press Start**; first proceed to §5\.5\.

![04\-deployed\-restart\-motion\.png](../assets/sop_en/04-deployed-restart-motion.png)

> - Deploy will automatically stop the ongoing teleoperation session, and you can repeat this operation at any time to upgrade the code\.
> 
> - If the Code field displays "Code not deployed / Code needs deploy", simply redeploy\.
> 
> - If "SSH failed" is displayed, check the robot's network and SSH account\.
> 
> 

### Restart the motion controller \(optional · for full\-body gait to take effect\)

1. If Deploy changes the gait configuration \(during initial deployment or upgrade\), **the motion controller must be restarted**: hold the robot **steadily** \(or use a lifting device\), and restart motion in accordance with the procedures\.

2. Before the restart, pressing Start will be intercepted by the APP \(with a prompt "Restart motion before Start"\)\. After the restart is completed, this prompt will no longer appear in the status line of the detail card, and you can proceed accordingly\.

### Start Teleoperation \(Start\)

1. Ensure the robot is in **Walking **mode and stands stably, then click **Start**\.

2. The status bar displays **"Starting teleop…"**\(buttons temporarily disabled\):

![05\-starting\.png](../assets/sop_en/05-starting.png)

3. After startup is complete: The Teleop status box changes **Teleop running** \(green\), the Stop button becomes red and available, and the Pose link shows as connected \(LAN/Wi\-Fi\)\. **Keep the initial posture as consistent with the robot as possible**, the headset status message turns green **"Body tracking is live"**:

![06\-running\-live\.png](../assets/sop_en/06-running-live.png)

### Teleoperation Control

|**Input**|**Action**|
|---|---|
|**the A key**|Enter real\-time teleoperation \(tracking \+ policy deployment\) from the Walking state|
|**Y key**|Pause \(maintain current posture\) / Press again to resume|
|**B key**|Exit teleoperation to return to Walking mode; first bring both hands together without resistance, then fold them to rest \(do not touch anything\)|
|**X key**|Non\-functional \(design\-intended omission to prevent accidental touches\)|
|**joystick**|Walking speed in Walking mode|
|**Trigger \(Left/Right\)**|In teleoperation, the opening and closing of the left and right dexterous hands are linearly controlled according to the button pressing amount \(the hands remain in the parked position in the Walking state\)|
|Key Points for Operation:<br>|1. Press **A **to enter teleoperation, first make small movements to confirm that tracking and Retargeting function properly \(the ROBOT model on the right follows\), then gradually increase the amplitude of your movements\.<br>2. When performing full\-body movements such as squatting down and standing up, keep your feet aligned with the robot's support surface; release the trigger to return both hands to the neutral position\.<br>3. Press **Y **when you need to pause for observation \(maintain the current posture\), and press Y again to resume\.<br>4. To end teleoperation, press **B **to return to Walking—— **after the hands\-down action is completed **before approaching the robot\.|

### Stop

1. First press **B **to exit teleoperation \(the robot returns to Walking mode\), then click **Stop **to close the teleoperation session on the robot side\.

2. The status line displays **"Stopping teleop…"**:

![07\-stopping\.png](../assets/sop_en/07-stopping.png)

3. After completion, it displays **"Teleop stopped\. "**, the Teleop field changes to "stopped", and the Start button reverts to green and becomes available:

![08\-stopped\.png](../assets/sop_en/08-stopped.png)

### Shutdown Sequence

1. Confirm that the status is "Teleop stopped\. " and the robot has stood stably in the Walking state\.

2. If LAN DHCP is enabled, first **turn off **it \(Step 7 of §5\.9\)\.

3. Unplug the PICO network cable/adapter → the headset exits the APP \(the X icon in the corner\) → power off the robot in accordance with the standard procedure\.

### LAN DHCP Wired Direct Connection \(Optional\)

Applicable scenarios: When there is severe Wi\-Fi interference or a low\-latency pose link is required\. Turn off Wi\-Fi and use an Ethernet cable to connect the PICO \(USB\-C to Ethernet adapter\) directly to the robot\.

1. **Disabled by default**\. Before deployment is completed, the button will be displayed as "LAN DHCP · Deploy first"\(grayed out\)\.

2. After deployment is complete, the button will change to **"LAN DHCP off · Turn on"**, click to enable:

![09\-lan\-dhcp\-deploy\-first\.png](../assets/sop_en/09-lan-dhcp-deploy-first.png)

3. Enable status bar prompts upon activation, and the button will change to **"LAN DHCP on · Turn off"**:

![10\-lan\-dhcp\-on\-reconnect\.png](../assets/sop_en/10-lan-dhcp-on-reconnect.png)

4. Connect the PICO to the robot's LAN port via **USB\-C to Ethernet adapter \+ Ethernet cable**; if the adapter is already plugged in, **re\-plug it once **to trigger Android to immediately re\-initiate DHCP\. The PICO will obtain an IP address in the range of `192.168.10.200–219/24`, while the robot remains at `192.168.10.102/24`\.

5. When the Pose link row on the panel changes to **LAN**, it means the pose link is now using a wired connection; you can turn off the headset's Wi\-Fi at this point\.

6. Operational status \(DHCP remains enabled\):

![12\-lan\-dhcp\-on\-running\.png](../assets/sop_en/12-lan-dhcp-on-running.png)

7. **Turn off after use**: Click "Turn off"\. After it is turned off, the status bar prompts that the existing lease will expire within two minutes:

![11\-lan\-dhcp\-off\-leases\.png](../assets/sop_en/11-lan-dhcp-off-leases.png)

> ⚠️ When DHCP is enabled, it **persists across robot restarts**; if enabled on a shared LAN, it will conflict with other DHCP servers — **turn it off immediately after use for direct connections**\. If the button displays **"LAN DHCP error · Turn off"**, first click to turn it off \(restore to default\), check the network port/Ethernet cable, then try again:
> 
> 

![13\-lan\-dhcp\-error\.png](../assets/sop_en/13-lan-dhcp-error.png)


```

---

## Status Quick Reference

### HUD Tracking Status Line \(YOU Area Color\)

|**Status Sentence**|**Color**|**Description / Handling**|
|---|---|---|
|Select a robot to send tracking|White|No robot selected: Select one from the list|
|Sending body tracking\. Retarget has not arrived\.|White|Tracking has been sent, waiting for the bot to postback Retargeting \(normal transition state\)|
|**Body tracking is live**|Green|The tracking link is closed\-loop and normal teleoperation is available\.|
|Body tracking is limited|Orange|Limited tracking quality: Check for occlusion, worn accessories, or calibration issues|
|Body tracking is incomplete|Orange|Insufficient joint data \(\<10 or invalid pelvis\): Check Tracker placement|
|No body tracking|Orange|No tracking data: Check headset fit and APP permissions|
|Checking body tracking|—|Starting detection, please wait|
|Body tracking is not calibrated / needs calibration|Orange|Recalibrate the body|
|Motion trackers are missing / not ready / not visible|Orange|Check Ankle Tracker Wear and Visibility|

### Detail Card Status Grid

|**status case**|**value**|**Meaning**|
|---|---|---|
|Mode|Walking \(Green\)|Walking mode, available to Start|
|Mode|Mode …|Mode not detected \(please wait / check motion controller\)|
|Teleop|Teleop running（green）|Teleoperation session in progress \(Stop available\)|
|Teleop|Teleop stopped|Session has stopped \(Start is available when in Walking mode\)|
|Teleop|Launch still running|Residual startup processes exist, please stop and clean them up first|
|Code|Code is current（green）|The robot code is consistent with the payload built into the APP|
|Code|Code not deployed / needs deploy|Need to redeploy|
|Code|SSH failed|SSH connection failed\. Please check the network/account\.|
|Hands|Actuated hands|Dexterous Hand Version \(Revo2\)|
|Hands|Fixed fists|Fixed Fist Version \(No Hand Control\)|
|LAN DHCP|Deploy first（grey）|Not deployed|
|LAN DHCP|off · Turn on / on · Turn off|Off/On \(see §5\.3\)|
|LAN DHCP|error · Turn off|DHCP exception, click Close to reset|

### 6\.3 Button Usability

|**Button**|**Applicable Conditions**|
|---|---|
|Deploy|Robot selected and no operation in progress|
|Start|Mode = Walking and Teleop = stopped \(whole\-body gait is intercepted when pending restart\)|
|Stop|Teleop running or residual startup processes|
|LAN DHCP|Deployed, non\-SIM identity, no operations in progress|

## Troubleshooting for Common Issues

|**phenomenon**|**Possible Causes**|**process**|
|---|---|---|
|Robots cannot be detected in the list|Different network segments / The robot\-side service is not running / Wired connection failed to trigger DHCP|Check network connectivity; for wired scenarios, re\-plug the adapter; §5\.3|
|Deploy stuck at connecting|SSH connection failure \(network/account issue\)|Ping the bot; verify account availability|
|Deploy shows SSH failed|Ditto|Ditto|
|The Start button is grayed out|Non\-Walking / Session Residue / Full\-Body Gait Pending Restart|Check the Mode grid; stop residual operations first; restart the motion as prompted|
|Start display "Restart motion before Start"|Full\-body gait configuration installed but not activated|Hold the robot steady and restart the motion controller before starting|
|**The dexterous hand remains completely stationary**|The Model in robot\_info\.txt is Booster T2 \(finger commands are automatically disabled at startup\)|Switch back to Booster T2 Hand and then redeploy; or temporarily export BOOSTER\_HAND\_CONTROL= 1 and then restart the session|
|Trigger control hand invalid|Not yet in teleoperation \(the Walking parking position is normal\)|First press A to enter Teleop, then pull the trigger|
|HUD keeps showing "Retarget has not arrived"|Attitude link not established<br>|Check whether the Pose link is connected via LAN/Wi\-Fi; for wired scenarios, inspect the Ethernet cable and DHCP|
|Pose link shows LAN but with high latency|wireless interference|Switch to wired direct connection \(§5\.3\)|
|Launch still displayed as running after Stop|Residual tmux sessions|Click Stop again to clear; use SSH to run tmux ls for checking|







