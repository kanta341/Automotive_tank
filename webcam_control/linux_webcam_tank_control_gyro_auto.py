import os
import json
import math
import socket
import subprocess
import threading
import time

import adafruit_ads1x15.ads1115 as ADS
import adafruit_mpu6050
import board
import busio
from adafruit_ads1x15.analog_in import AnalogIn
from gpiozero import Motor, Robot, Servo
from gpiozero.pins.pigpio import PiGPIOFactory


RAD_TO_DEG = 180.0 / math.pi
I2C_LOCK = threading.Lock()


# --- 1. System & USB Webcam Video Setup ---
if os.system("pgrep pigpiod > /dev/null") != 0:
    print("Starting pigpiod daemon...")
    os.system("sudo pigpiod")
    time.sleep(1)

PC_VIDEO_IP = os.getenv("PC_VIDEO_IP", "172.20.10.2")
VIDEO_PORT = int(os.getenv("VIDEO_PORT", "8000"))
VIDEO_DEVICE = os.getenv("VIDEO_DEVICE", "/dev/video0")
VIDEO_WIDTH = int(os.getenv("VIDEO_WIDTH", "1280"))
VIDEO_HEIGHT = int(os.getenv("VIDEO_HEIGHT", "720"))
VIDEO_FPS = int(os.getenv("VIDEO_FPS", "30"))
VIDEO_BITRATE = os.getenv("VIDEO_BITRATE", "2000k")
VIDEO_INPUT_FORMAT = os.getenv("VIDEO_INPUT_FORMAT", "mjpeg")

video_command = [
    "ffmpeg",
    "-hide_banner",
    "-loglevel",
    "warning",
    "-f",
    "v4l2",
    "-input_format",
    VIDEO_INPUT_FORMAT,
    "-video_size",
    f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
    "-framerate",
    str(VIDEO_FPS),
    "-i",
    VIDEO_DEVICE,
    "-an",
    "-c:v",
    "libx264",
    "-preset",
    "ultrafast",
    "-tune",
    "zerolatency",
    "-pix_fmt",
    "yuv420p",
    "-profile:v",
    "baseline",
    "-g",
    str(VIDEO_FPS),
    "-keyint_min",
    str(VIDEO_FPS),
    "-bf",
    "0",
    "-x264-params",
    f"repeat-headers=1:keyint={VIDEO_FPS}:min-keyint={VIDEO_FPS}:scenecut=0",
    "-b:v",
    VIDEO_BITRATE,
    "-flush_packets",
    "1",
    "-f",
    "h264",
    f"udp://{PC_VIDEO_IP}:{VIDEO_PORT}?pkt_size=1316",
]
video_process = subprocess.Popen(video_command)
print(f"Streaming USB webcam {VIDEO_DEVICE} to udp://{PC_VIDEO_IP}:{VIDEO_PORT}")
print(
    "Webcam format: "
    f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}@{VIDEO_FPS} input={VIDEO_INPUT_FORMAT} bitrate={VIDEO_BITRATE}"
)

# --- 2. Network Setup (PC Remote Control) ---
UDP_IP = "0.0.0.0"
UDP_PORT = int(os.getenv("CONTROL_PORT", "5005"))
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))
sock.settimeout(False)

print(f"Listening for PC remote control data on port {UDP_PORT}...")
print("Expected UDP format: left,right,yaw,pitch,fire,isGameActive")

# --- 3. Hardware Setup ---
factory = PiGPIOFactory()
tank = Robot(left=(23, 24), right=(17, 27))
turret = Motor(forward=5, backward=6)
gun_servo = Servo(12, pin_factory=factory)

# --- Battery Monitor Setup (ADS1115) ---
try:
    i2c = busio.I2C(board.SCL, board.SDA)
    ads = ADS.ADS1115(i2c)
    battery_channel = AnalogIn(ads, 0)
    battery_monitor_active = True
except Exception as e:
    print(f"Failed to initialise ADS1115: {e}")
    battery_monitor_active = False

# --- 4. State Variables ---
SERVO_FILE = "servo_memory.txt"
try:
    with open(SERVO_FILE, "r") as f:
        current_servo_val = float(f.read().strip())
        print(f"Loaded last gun elevation: {round(current_servo_val, 2)}")
except (FileNotFoundError, ValueError):
    current_servo_val = 0.0
    print("No servo memory found. Defaulting to 0.0")

running = True
is_game_active = 0
current_yaw = 0.0
current_pitch = 0.0
fire_command = 0
low_battery_cutoff = False
last_packet_time = 0.0

target_left = 0.0
target_right = 0.0
current_left = 0.0
current_right = 0.0

ACCEL_RATE = 0.05
MOTOR_TICK = 0.02

SERVO_SPEED = 0.015
TICK_RATE = 0.01
turret_speed = 0.8
LOW_VOLTAGE_LIMIT = 12.5
VOLTAGE_MULTIPLIER = 3.98
COMM_TIMEOUT = float(os.getenv("COMM_TIMEOUT", "0.5"))

# --- Gyro Camera Pitch Setup ---
MPU_ADDRESS = int(os.getenv("MPU_ADDRESS", "0x68"), 0)
GYRO_HZ = float(os.getenv("GYRO_HZ", "50"))
GYRO_CALIBRATION_SECONDS = float(os.getenv("GYRO_CALIBRATION_SECONDS", "2.0"))
GYRO_LOW_PASS_ALPHA = float(os.getenv("GYRO_LOW_PASS_ALPHA", "0.85"))
GYRO_DEADBAND = float(os.getenv("GYRO_DEADBAND", "0.015"))
ACCEL_Y_AXIS_SIGN = float(os.getenv("ACCEL_Y_AXIS_SIGN", "1.0"))
CAMERA_HEIGHT_MM = float(os.getenv("CAMERA_HEIGHT_MM", "120.0"))
CAMERA_BASE_PITCH_DEG = float(os.getenv("CAMERA_BASE_PITCH_DEG", "0.0"))
CAMERA_POSE_PORT = int(os.getenv("CAMERA_POSE_PORT", "5010"))
ENABLE_GYRO_CAMERA_POSE = os.getenv("ENABLE_GYRO_CAMERA_POSE", "1") != "0"


def clamp(value, min_value=-1.0, max_value=1.0):
    return max(min(value, max_value), min_value)


def deadband(value, threshold):
    if abs(value) < threshold:
        return 0.0
    return value


def joystick_ctl(current_yaw):
    if current_yaw > 0.05:
        updated_yaw = (current_yaw / 2.0) + 0.3
    elif current_yaw < -0.05:
        updated_yaw = (current_yaw / 2.0) - 0.3
    else:
        updated_yaw = 0
    return updated_yaw


def calibrate_y_gyro(mpu, seconds, hz):
    sample_count = max(1, int(seconds * hz))
    total = 0.0
    print(f"Calibrating MPU6050 y-axis gyro for {seconds:.1f}s. Keep the tank still...")
    for _ in range(sample_count):
        with I2C_LOCK:
            _, gy, _ = mpu.gyro
        total += gy
        time.sleep(1.0 / hz)
    bias = total / sample_count
    print(f"MPU6050 y-axis gyro bias: {bias:+.5f} rad/s")
    return bias


def calibrate_y_accel_reference(mpu, seconds, hz):
    sample_count = max(1, int(seconds * hz))
    total_x = 0.0
    total_z = 0.0
    print(f"Calibrating MPU6050 gravity reference for {seconds:.1f}s. Keep the tank still...")
    for _ in range(sample_count):
        with I2C_LOCK:
            ax, _, az = mpu.acceleration
        total_x += ax
        total_z += az
        time.sleep(1.0 / hz)
    ref_x = total_x / sample_count
    ref_z = total_z / sample_count
    print(f"MPU6050 gravity reference: ax={ref_x:+.3f} m/s^2 az={ref_z:+.3f} m/s^2")
    return ref_x, ref_z


def accel_y_axis_angle_deg(accel_xyz, reference_xz):
    ax, _, az = accel_xyz
    ref_x, ref_z = reference_xz
    cross = ref_x * az - ref_z * ax
    dot = ref_x * ax + ref_z * az
    return ACCEL_Y_AXIS_SIGN * math.atan2(cross, dot) * RAD_TO_DEG


def gyro_camera_pose_sender():
    if not ENABLE_GYRO_CAMERA_POSE:
        print("Gyro camera pose sender disabled.")
        return

    try:
        imu_i2c = busio.I2C(board.SCL, board.SDA)
        mpu = adafruit_mpu6050.MPU6050(imu_i2c, address=MPU_ADDRESS)
        gyro_bias_y = calibrate_y_gyro(mpu, GYRO_CALIBRATION_SECONDS, GYRO_HZ)
        accel_reference_xz = calibrate_y_accel_reference(mpu, GYRO_CALIBRATION_SECONDS, GYRO_HZ)
    except Exception as exc:
        print(f"Failed to initialise MPU6050 gyro camera pose sender: {exc}")
        return

    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_target = (PC_VIDEO_IP, CAMERA_POSE_PORT)
    interval = 1.0 / max(1.0, GYRO_HZ)
    filtered_y = 0.0
    y_axis_angle_rad = 0.0
    last_time = time.monotonic()
    last_print = 0.0

    print(
        "Sending gyro camera pose to "
        f"udp://{PC_VIDEO_IP}:{CAMERA_POSE_PORT} "
        "(IPM pitch = base_pitch - y_axis_angle)"
    )

    while running:
        loop_start = time.monotonic()
        dt = max(1e-4, loop_start - last_time)
        last_time = loop_start

        try:
            with I2C_LOCK:
                _, raw_gyro_y, _ = mpu.gyro
                accel_xyz = mpu.acceleration
            corrected_y = deadband(raw_gyro_y - gyro_bias_y, GYRO_DEADBAND)
            filtered_y = GYRO_LOW_PASS_ALPHA * filtered_y + (1.0 - GYRO_LOW_PASS_ALPHA) * corrected_y
            y_axis_angle_rad += filtered_y * dt
            y_axis_angle_rad = (y_axis_angle_rad + math.pi) % (2.0 * math.pi) - math.pi

            y_axis_angle_deg = y_axis_angle_rad * RAD_TO_DEG
            accel_angle_deg = accel_y_axis_angle_deg(accel_xyz, accel_reference_xz)
            ipm_pitch_deg = CAMERA_BASE_PITCH_DEG - y_axis_angle_deg
            packet = json.dumps(
                {
                    "heightMm": CAMERA_HEIGHT_MM,
                    "basePitchDeg": CAMERA_BASE_PITCH_DEG,
                    "yAxisAngleDeg": y_axis_angle_deg,
                    "accelYAxisAngleDeg": accel_angle_deg,
                    "pitchDeg": ipm_pitch_deg,
                }
            ).encode("utf-8")
            udp_sock.sendto(packet, udp_target)

            if loop_start - last_print > 1.0:
                print(
                    "gyro camera pose = "
                    f"yAxisAngle:{y_axis_angle_deg:+.2f}deg "
                    f"accelY:{accel_angle_deg:+.2f}deg "
                    f"ipmPitch:{ipm_pitch_deg:+.2f}deg"
                )
                last_print = loop_start

        except Exception as exc:
            print(f"MPU6050 gyro camera pose error: {exc}")
            time.sleep(0.5)

        elapsed = time.monotonic() - loop_start
        if elapsed < interval:
            time.sleep(interval - elapsed)

    udp_sock.close()


def udp_listener():
    global current_yaw, current_pitch, running, is_game_active
    global target_left, target_right, fire_command, last_packet_time

    while running:
        latest_data = None
        while True:
            try:
                data, _ = sock.recvfrom(1024)
                latest_data = data
            except BlockingIOError:
                break

        if latest_data:
            try:
                message = latest_data.decode("utf-8").strip()
                parts = message.split(",")

                if len(parts) >= 6:
                    target_left = clamp(float(parts[0]))
                    target_right = clamp(float(parts[1]))
                    current_yaw = clamp(float(parts[2]))
                    current_pitch = clamp(float(parts[3]))
                    fire_command = int(parts[4])
                    is_game_active = int(parts[5])
                    last_packet_time = time.time()

                    print(
                        "remote = "
                        f"L:{target_left:.2f} R:{target_right:.2f} "
                        f"Yaw:{current_yaw:.2f} Pitch:{current_pitch:.2f} "
                        f"Fire:{fire_command} Active:{is_game_active}"
                    )
                else:
                    print(f"Ignoring malformed packet: {message}")

            except Exception as e:
                print(f"Error parsing UDP data: {e}")

        if last_packet_time > 0 and time.time() - last_packet_time > COMM_TIMEOUT:
            if is_game_active != 0 or target_left != 0.0 or target_right != 0.0:
                print("Control timeout. Stopping tank.")
            is_game_active = 0
            target_left = 0.0
            target_right = 0.0
            tank.stop()

        time.sleep(0.01)


def update_aiming():
    global current_servo_val, running

    turret_moving = False
    gun_moving = False

    while running:
        if not low_battery_cutoff:
            try:
                yaw_power = current_yaw / 4
                if yaw_power >= 0.05:
                    turret.backward(min(abs(yaw_power) * turret_speed, 1.0))
                    turret_moving = True
                elif yaw_power <= -0.05:
                    turret.forward(min(abs(yaw_power) * turret_speed, 1.0))
                    turret_moving = True
                elif turret_moving:
                    turret.stop()
                    turret_moving = False

                if abs(current_pitch) > 0.05:
                    current_servo_val += joystick_ctl(current_pitch) * SERVO_SPEED
                    current_servo_val = max(min(current_servo_val, 0.5), -0.5)
                    gun_servo.value = current_servo_val
                    gun_moving = True
                elif gun_moving:
                    gun_servo.detach()
                    gun_moving = False

            except Exception as e:
                print(f"Aiming Thread Error Caught: {e}")

            time.sleep(TICK_RATE)


def monitor_battery():
    global running, low_battery_cutoff
    while running and battery_monitor_active:
        try:
            with I2C_LOCK:
                raw_voltage = battery_channel.voltage
            pack_voltage = raw_voltage * VOLTAGE_MULTIPLIER

            print(f"Battery Check: {pack_voltage:.2f}V (Raw ADC: {raw_voltage:.2f}V)")

            if pack_voltage < LOW_VOLTAGE_LIMIT and not low_battery_cutoff:
                print("\n!!! CRITICAL LOW BATTERY - MOTORS LOCKED !!!\n")
                low_battery_cutoff = True
                tank.stop()
                turret.stop()
                gun_servo.detach()

        except Exception as e:
            print(f"Battery monitor error: {e}")

        time.sleep(5)


def smooth_motor_driver():
    global current_left, current_right, target_left, target_right, running

    while running:
        if is_game_active == 1 and not low_battery_cutoff:
            if current_left < target_left:
                current_left = min(current_left + ACCEL_RATE, target_left)
            elif current_left > target_left:
                current_left = max(current_left - ACCEL_RATE, target_left)

            if current_right < target_right:
                current_right = min(current_right + ACCEL_RATE, target_right)
            elif current_right > target_right:
                current_right = max(current_right - ACCEL_RATE, target_right)

            tank.left_motor.value = round(current_left, 3)
            tank.right_motor.value = round(current_right, 3)

        else:
            tank.stop()
            current_left = 0.0
            current_right = 0.0
            target_left = 0.0
            target_right = 0.0

        time.sleep(MOTOR_TICK)


print("Attempting to start background threads...")
threading.Thread(target=udp_listener, daemon=True).start()
threading.Thread(target=update_aiming, daemon=True).start()
threading.Thread(target=monitor_battery, daemon=True).start()
threading.Thread(target=smooth_motor_driver, daemon=True).start()
threading.Thread(target=gyro_camera_pose_sender, daemon=True).start()
print("Threads started successfully!")

print("Tank Script Started. PC auto-follow/remote-control mode with USB webcam video and gyro IPM pitch.")

while running:
    try:
        time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down script...")
        running = False
        break

tank.stop()
turret.stop()
gun_servo.detach()
sock.close()

if video_process.poll() is None:
    video_process.terminate()
    try:
        video_process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        video_process.kill()

try:
    with open(SERVO_FILE, "w") as f:
        f.write(str(current_servo_val))
except Exception as e:
    print(f"Failed to save servo position: {e}")
