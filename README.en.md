# Automotive Tank

`automotive_tank` is a PC-assisted autonomous driving stack for a tank-style RC vehicle. The system streams camera images from a Raspberry Pi/Linux vehicle to a PC, runs real-time perception and local mapping on the PC, and sends motion commands back to the vehicle over UDP.

The project currently combines:

- Raspberry Pi/Linux-side camera streaming and motor control
- PC-side UDP remote driving
- real-time semantic segmentation overlay
- YOLO + ByteTrack human detection
- IPM-based BEV generation using fixed camera parameters
- command-based dead-reckoning pose estimation
- BEV traversability mapping with later observations overwriting older map cells
- autonomous person-following with obstacle avoidance

Large local assets such as model weights are kept out of Git. Place them under `img_process/model/` on machines that run the vision pipeline.

## Directory Layout

```text
automotive_tank/
  README.md
  README.en.md
  .gitignore
  img_process/
    scr/
      image_pipeline.py
    model/                  # local only, ignored by Git
  native/
    automotive_tank_native.cpp
    setup.py
  tank_control/
    linux_tank_control.py
    pc_remote_client.py
    pc_vision_remote_client.py
    pc_auto_follow_client.py
    local_mapping.py
    pc_gamepad_remote_client.py
  webcam_control/
    linux_webcam_tank_control.py
    linux_webcam_tank_control_gyro.py
    linux_webcam_tank_control_gyro_auto.py
    pc_webcam_vision_remote_client.py
    pc_webcam_vision_remote_client_gyro.py
    pc_webcam_auto_follow_client_gyro.py
    auto_follow_planner.py
    auto_follow_controller.py
```

## Runtime Roles

Linux/Raspberry Pi:

- streams H.264 camera video to the PC on UDP `8000`
- receives control packets from the PC on UDP `5005`
- applies smoothed left/right motor output
- keeps support for turret/gun commands, although the keyboard clients currently send neutral turret/gun values
- monitors battery voltage through ADS1115 when available

PC:

- receives the UDP video stream
- sends tank control packets
- optionally runs segmentation, YOLO human detection, ByteTrack IDs, and BEV display
- estimates vehicle pose from motor commands when running the auto-follow client
- fuses BEV traversability observations into a local occupancy map

## Linux Side

Run on the tank:

```bash
python3 tank_control/linux_tank_control.py
```

The default PC video destination is:

```text
172.20.10.2:8000
```

Override it if the PC IP changes:

```bash
PC_VIDEO_IP=<PC_IP_ADDRESS> python3 tank_control/linux_tank_control.py
```

## PC Keyboard Control

Run on the PC:

```bash
python3 tank_control/pc_remote_client.py --linux-ip <LINUX_IP_ADDRESS>
```

Keyboard controls:

- `w`: both motors forward
- `s`: both motors backward
- `d`: left motor forward
- `c`: left motor backward
- `a`: right motor forward
- `z`: right motor backward
- `space`: stop commands
- `q` or `Esc`: quit

The physical motor direction is inverted relative to the original numeric convention. The PC client therefore sends negative values for forward motion and positive values for backward motion.

Default command values sent to Linux:

- `w`: both motors forward -> `left=-1.00`, `right=-1.00`
- `s`: both motors backward -> `left=1.00`, `right=1.00`
- `d`: left motor forward -> `left=-1.00`, `right=0.00`
- `c`: left motor backward -> `left=1.00`, `right=0.00`
- `a`: right motor forward -> `left=0.00`, `right=-1.00`
- `z`: right motor backward -> `left=0.00`, `right=1.00`

Reduce motor output for cautious tests:

```bash
python3 tank_control/pc_remote_client.py --linux-ip <LINUX_IP_ADDRESS> --motor-power 0.30
```

## PC Vision + Control

Run on the PC when you want live segmentation, human detection, and BEV:

```bash
python3 tank_control/pc_vision_remote_client.py --linux-ip <LINUX_IP_ADDRESS>
```

This client keeps the same keyboard driving controls as `pc_remote_client.py`, and additionally opens:

- `Tank Segmentation + Person Detection`
  - semantic segmentation overlay
  - semantic region labels for major segmented areas
  - YOLO + ByteTrack person bounding boxes
- `Tank BEV`
  - IPM-based bird's-eye view from floor-like semantic regions

BEV floor-like labels include `floor`, `sidewalk`, `road`, `grass`, `earth`, `field`, `sand`, `path`, `stairs`, `stairway`, `runway`, `dirt track`, `land`, `step`, `water`, and `bed`.

The display windows intentionally do not draw debug/status text over the real-time images. The only text drawn on the overlay is semantic class labeling for segmented regions.

Useful options:

```bash
python3 tank_control/pc_vision_remote_client.py \
  --linux-ip <LINUX_IP_ADDRESS> \
  --device auto \
  --vision-width 640 \
  --vision-height 360 \
  --camera-height-mm 120 \
  --camera-pitch-deg 0
```

The vision pipeline uses:

- SegFormer: `img_process/model/segformer-b0-finetuned-ade-512-512/`
- YOLO: `img_process/model/yolo11n.pt`
- ByteTrack: `img_process/model/bytetrack.yaml`

The image pipeline implementation is in `img_process/scr/image_pipeline.py`.

## USB Webcam Runtime

If the Raspberry Pi CSI camera connector is unavailable, use the USB webcam runtime in `webcam_control/`.

Linux/Raspberry Pi side:

```bash
python3 webcam_control/linux_webcam_tank_control.py
```

PC side:

```bash
python3 webcam_control/pc_webcam_vision_remote_client.py --linux-ip <LINUX_IP_ADDRESS>
```

The Linux script keeps the same control packet format and motor logic as `linux_tank_control.py`, but captures `/dev/video0` with `ffmpeg` instead of `rpicam-vid`. See `webcam_control/README.md` for USB camera format and resolution options.

The gyro USB-webcam runtime combines two IMU cues for IPM pitch. The Linux side sends the integrated MPU6050 y-axis gyro angle and an accelerometer-derived gravity angle to the PC. The PC side uses gyro integration while the tank is moving, and when the video image is nearly stationary it corrects that angle toward the accelerometer gravity direction to suppress gyro drift.

For USB-webcam person following, use `webcam_control/linux_webcam_tank_control_gyro_auto.py` on the tank and `webcam_control/pc_webcam_auto_follow_client_gyro.py` on the PC. The PC client is split into a planning module and a control module: `auto_follow_planner.py` generates a local path from the BEV occupancy grid, and `auto_follow_controller.py` tracks that path with differential motor commands. The planner follows YOLO person detections, cruises forward when no person is visible, avoids occupied BEV regions, and shows candidate paths, the selected path, the local target point, and obstacle-decision regions directly on the BEV window.

## C++ Native Module

The realtime BEV mask generation and planning rollout can optionally use a C++ pybind11 module in `native/automotive_tank_native.cpp`.

Native kernels:

- `build_bev_masks`: creates IPM BEV `traversable`, `obstacle`, and `observed` masks
- `rollout_candidates`: generates and scores local BEV trajectory candidates

The Python code automatically falls back to the NumPy/OpenCV implementation when the native module is not built.

```bash
cd automotive_tank/native
python3 -m pip install pybind11
python3 setup.py build_ext --inplace
```

## PC Auto Follow

Run this client when you want the tank to move automatically from camera perception:

```bash
python3 tank_control/pc_auto_follow_client.py --linux-ip <LINUX_IP_ADDRESS>
```

Behavior:

- If YOLO + ByteTrack sees a person, the tank drives toward the person's horizontal image direction.
- If no person is detected, the tank normally moves forward.
- If BEV detects an obstacle in the forward corridor, the tank turns toward the side with fewer nearby obstacles.
- If vision processing briefly drops a frame or has no fresh result, the PC keeps sending the last auto command instead of immediately sending stop.
- If vision results stay stale for too long, the PC stops the auto command as a safety fallback.
- The PC estimates tank pose from the left/right motor commands and overlays each BEV traversability result onto a local occupancy map.
- When the same map cell is observed as both traversable and blocked over time, the later observation overwrites the older one.
- `space` toggles between auto mode and manual keyboard mode.
- In manual mode, the keys are the same as `pc_remote_client.py`: `w/s`, `d/c`, `a/z`.
- `q` or `Esc` quits.

Useful tuning options:

```bash
python3 tank_control/pc_auto_follow_client.py \
  --linux-ip <LINUX_IP_ADDRESS> \
  --follow-speed 0.55 \
  --cruise-speed 0.35 \
  --obstacle-distance-mm 900 \
  --obstacle-corridor-half-width-mm 260 \
  --vision-stale-stop-seconds 2.0 \
  --wheel-base-mm 170 \
  --max-wheel-speed-mm-s 450 \
  --map-resolution-mm 40 \
  --bev-obstacle-near-keep-mm 350
```

The auto client uses the same inverted motor convention as the keyboard client: semantic forward motion is converted to negative `left/right` values before sending to Linux.

The Linux controller still has its own communication timeout. Keep the PC auto client running continuously; it sends UDP control packets at 50 Hz even when the vision pipeline is processing in the background.

Local mapping is dead reckoning only; there are no wheel encoders or external localization sensors in this estimate. Tune these values on the actual tank:

- `--max-wheel-speed-mm-s`: estimated full-power wheel speed
- `--wheel-base-mm`: effective left/right track spacing
- `--left-motor-scale`, `--right-motor-scale`: correction for left/right motor mismatch
- `--motor-ramp-per-s`: estimated command ramp rate; default `2.5` matches the Linux motor ramp
- `--map-size-mm`, `--map-resolution-mm`: local occupancy map size and cell resolution
- `--bev-obstacle-near-keep-mm`: depth kept as blocked for each connected non-floor BEV region

The BEV obstacle mask intentionally keeps only the near side of each connected non-floor region. This reduces false blocked areas caused by tall objects being projected onto the ground plane by IPM. Farther cells in that same projected blob are treated as traversable, so later observations from a better angle can cleanly overwrite older map cells.

## UDP Control Packet

PC sends this packet to Linux UDP port `5005`:

```text
left,right,yaw,pitch,fire,isGameActive
```

Example:

```text
1.00,1.00,0.00,0.00,0,1
```

Value ranges:

- `left`, `right`, `yaw`, `pitch`: `-1.0` to `1.0`
- `fire`: reserved, currently `0`
- `isGameActive`: `0` or `1`

The current keyboard clients send:

```text
yaw=0.00
pitch=0.00
fire=0
```

Linux receives `left` and `right` as target values, then ramps each motor toward the target by `0.05` every `0.02 s`. A command from `0.00` to `1.00` or `-1.00` therefore reaches full output in about `0.4 s`.

## PC Gamepad Client

`pc_gamepad_remote_client.py` is retained for later use, but it depends on the controller being visible to pygame as a gamepad. List detected gamepads:

```bash
python3 tank_control/pc_gamepad_remote_client.py --list-gamepads
```

If pygame reports `Found 0 gamepad(s).`, use the keyboard or vision client instead.

## Dependencies

PC side:

- Python 3
- OpenCV Python (`cv2`)
- NumPy
- Pillow
- PyTorch
- transformers
- ultralytics
- FFmpeg
- pygame only for `pc_gamepad_remote_client.py`

Linux/Raspberry Pi side:

- Python 3
- `gpiozero`
- `pigpio`
- `rpicam-vid`
- `adafruit-circuitpython-ads1x15`
- `board`
- `busio`

## Git Policy

The Git repository should track source code and documentation only. Keep these local and ignored:

- `img_process/model/`
- generated outputs
- captures/videos
- virtual environments
- Python caches

## Project Notes

The software in this repository focuses on the perception, BEV projection, local mapping, remote-control, and autonomous-control layers. The physical tank platform and hardware-side construction were produced by another student; this repository builds on that platform to experiment with autonomous-vehicle-style perception and control on a compact RC vehicle.
