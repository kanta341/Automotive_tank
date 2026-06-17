# USB Webcam Control

This directory contains the USB-webcam version of the tank runtime.

Use this when the Raspberry Pi CSI camera connector is unavailable and a USB webcam appears in `lsusb` / `/dev/video*`.

## Linux/Raspberry Pi Side

Check the video device:

```bash
v4l2-ctl --list-devices
v4l2-ctl --device=/dev/video0 --list-formats-ext
```

Run on the tank:

```bash
python3 webcam_control/linux_webcam_tank_control.py
```

The script keeps the same motor/turret/battery logic as the CSI-camera runtime, but streams video with `ffmpeg` from a V4L2 USB webcam.

For the production gyro-compensated IPM runtime, use:

```bash
python3 webcam_control/linux_webcam_tank_control_gyro.py
```

This version keeps the same motor and USB webcam behavior, reads the MPU6050 y-axis gyro angle with the same preprocessing as `linux_mpu6050_monitor.py`, also estimates the y-axis angle from the accelerometer gravity vector, and sends both `yAxisAngleDeg` and `accelYAxisAngleDeg` to the PC on UDP `5010`. At startup, keep the tank still; the script records the current X/Z gravity vector as the zero-angle reference.

Default video settings:

```text
VIDEO_DEVICE=/dev/video0
VIDEO_WIDTH=1280
VIDEO_HEIGHT=720
VIDEO_FPS=30
VIDEO_INPUT_FORMAT=mjpeg
VIDEO_BITRATE=2000k
PC_VIDEO_IP=172.20.10.2
VIDEO_PORT=8000
CONTROL_PORT=5005
CAMERA_POSE_PORT=5010
ACCEL_Y_AXIS_SIGN=1.0
```

If the gravity-based y-axis angle moves in the opposite direction from the gyro angle, run with `ACCEL_Y_AXIS_SIGN=-1.0`.

Override them when needed:

```bash
VIDEO_DEVICE=/dev/video2 \
VIDEO_WIDTH=640 \
VIDEO_HEIGHT=480 \
VIDEO_FPS=15 \
VIDEO_INPUT_FORMAT=mjpeg \
PC_VIDEO_IP=<PC_IP_ADDRESS> \
python3 webcam_control/linux_webcam_tank_control.py
```

If the webcam does not support MJPEG at the selected resolution, try:

```bash
VIDEO_INPUT_FORMAT=yuyv422 python3 webcam_control/linux_webcam_tank_control.py
```

## PC Side

Run on the PC:

```bash
python3 webcam_control/pc_webcam_vision_remote_client.py --linux-ip <LINUX_IP_ADDRESS>
```

For gyro-compensated IPM, run:

```bash
python3 webcam_control/pc_webcam_vision_remote_client_gyro.py --linux-ip <LINUX_IP_ADDRESS>
```

The gyro client listens on UDP `5010` by default. A positive MPU6050 y-axis integrated angle means the camera is pointing upward, so the PC computes IPM pitch as:

```text
ipm_pitch_deg = camera_base_pitch_deg - y_axis_angle_deg
```

The PC gyro client displays the current gyro/IPM status on the video window:

- raw y-axis gyro angle
- gravity-based y-axis angle from the accelerometer
- applied y-axis angle
- IPM pitch
- active angle source
- image-based gyro hold ON/OFF
- image motion score

When the camera image is almost unchanged, the client treats the tank as stationary and corrects the applied angle toward the accelerometer gravity angle. During motion, it uses the gyro-integrated angle because short-term gyro motion is smoother than raw accelerometer tilt. Tune the image stationary threshold and gravity correction strength with:

```bash
python3 webcam_control/pc_webcam_vision_remote_client_gyro.py \
  --linux-ip <LINUX_IP_ADDRESS> \
  --gyro-image-hold-motion-threshold 2.0 \
  --stationary-accel-correction-alpha 0.08
```

Disable the stationary correction logic when needed:

```bash
python3 webcam_control/pc_webcam_vision_remote_client_gyro.py \
  --linux-ip <LINUX_IP_ADDRESS> \
  --disable-gyro-image-hold
```

This opens:

- `Tank USB Webcam Segmentation + Person Detection`
- `Tank USB Webcam BEV`

## USB Webcam Auto Follow

For YOLO person-following with BEV obstacle avoidance, run the Linux side:

```bash
python3 webcam_control/linux_webcam_tank_control_gyro_auto.py
```

Then run the PC side:

```bash
python3 webcam_control/pc_webcam_auto_follow_client_gyro.py --linux-ip <LINUX_IP_ADDRESS>
```

The auto-follow client uses the same USB webcam video stream, UDP motor command format, and gyro/gravity IPM correction as the normal gyro client. Internally it is split into:

- `auto_follow_planner.py`: local planning from the BEV occupancy grid
- `auto_follow_controller.py`: path tracking to left/right motor commands

The planner follows a common autonomous-driving local-planning structure:

1. Convert the semantic/IPM BEV output into occupied, traversable, and observed grid masks.
2. Choose a local target. If YOLO detects a person, the target is laterally shifted toward that person; otherwise it remains straight ahead.
3. Roll out a lattice of constant-curvature candidate paths in the tank coordinate frame.
4. Score each path by obstacle collision, clearance, unknown area, traversability, target alignment, progress, curvature, and smoothness.
5. Select the lowest-cost path and pass it to the controller.

The controller then uses a pure-pursuit-style lookahead point on the selected path to convert the plan into differential left/right motor commands.

Control behavior:

- `space`: switch between auto mode and manual keyboard mode
- auto mode: plan a BEV path toward the largest YOLO person detection
- if no person is detected: plan a forward cruise path
- if obstacles are in the way: choose a lower-cost candidate path around them
- manual mode: use the normal `w/s`, `d/c`, `a/z` keys

The BEV window overlays the planning result:

- gray: candidate paths
- green: selected path
- cyan cross: local target point
- yellow: front corridor used for obstacle scoring
- orange: left-side obstacle scoring region
- blue: right-side obstacle scoring region

Useful tuning options:

```bash
python3 webcam_control/pc_webcam_auto_follow_client_gyro.py \
  --linux-ip <LINUX_IP_ADDRESS> \
  --follow-speed 0.45 \
  --cruise-speed 0.30 \
  --planner-candidate-count 17 \
  --planner-horizon-mm 1500 \
  --safety-margin-mm 90 \
  --front-obstacle-ratio 0.025 \
  --front-corridor-half-width-mm 260 \
  --controller-lookahead-mm 650
```

For the normal PC webcam clients, keyboard controls are:

- `w`: both motors forward
- `s`: both motors backward
- `d`: left motor forward
- `c`: left motor backward
- `a`: right motor forward
- `z`: right motor backward
- `space`: stop commands
- `q` or `Esc`: quit

The PC receiver still expects H.264 UDP on port `8000`, so keep the PC `--width` and `--height` aligned with the Linux `VIDEO_WIDTH` and `VIDEO_HEIGHT`.
The Linux ffmpeg stream repeats H.264 headers and sends regular keyframes so the PC receiver can recover if it starts after the tank process or briefly loses packets.

Default USB webcam camera geometry:

```text
--camera-horizontal-fov-deg 47.9
--camera-vertical-fov-deg 28.1
--camera-height-mm 120
--camera-pitch-deg 0
```

The BEV/IPM calculation uses these values for each processed frame. Height and pitch can be updated later from an IMU/gyro pipeline without changing the vision code by enabling the optional camera-pose UDP listener:

```bash
python3 webcam_control/pc_webcam_vision_remote_client.py \
  --linux-ip <LINUX_IP_ADDRESS> \
  --camera-pose-udp-port 5010
```

The pose packet format is either CSV:

```text
height_mm,pitch_deg
```

or JSON:

```json
{"heightMm": 120, "pitchDeg": 0}
```

Until that mechanism is connected, the client uses the fixed default of `120 mm` height and `0 deg` pitch.

## MPU6050 Monitor

The tank can read an MPU6050 on the same I2C bus as the ADS1115 battery monitor.

Typical I2C addresses:

```text
ADS1115 : 0x48
MPU6050 : 0x68
```

Check the bus on the Raspberry Pi:

```bash
sudo i2cdetect -y 1
```

Install the MPU6050 library on the Raspberry Pi if needed:

```bash
pip install adafruit-circuitpython-mpu6050
```

Display gyro values and integrated gyro angles in real time:

```bash
python3 webcam_control/linux_mpu6050_monitor.py
```

The script calibrates gyro bias at startup, so keep the tank still for the first few seconds.
The displayed values are preprocessed with:

- startup gyro bias calibration
- low-pass filtering
- deadband around zero angular velocity
- angular integration

To send live camera pitch updates to the PC vision client:

```bash
python3 webcam_control/linux_mpu6050_monitor.py \
  --pose-udp-ip <PC_IP_ADDRESS> \
  --pose-udp-port 5010
```

Run the PC client with the matching listener:

```bash
python3 webcam_control/pc_webcam_vision_remote_client.py \
  --linux-ip <LINUX_IP_ADDRESS> \
  --camera-pose-udp-port 5010
```

By default, the y-axis integrated gyro angle is sent as camera pitch. If your MPU6050 mounting uses another axis for camera pitch, change it:

```bash
python3 webcam_control/linux_mpu6050_monitor.py \
  --pose-udp-ip <PC_IP_ADDRESS> \
  --camera-pitch-axis x
```

The monitor currently keeps camera height fixed at `120 mm`. Gyro-only angles still drift over time, but they are much more useful for short-term yaw/pitch correction than acceleration-integrated position.
