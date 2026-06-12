import os
import subprocess
import time
from gpiozero import Robot, Motor, Servo
from gpiozero.pins.pigpio import PiGPIOFactory
import threading
import socket
import adafruit_ads1x15.ads1115 as ADS
from adafruit_ads1x15.analog_in import AnalogIn
import board
import busio


# --- 1. System & Video Setup ---
if os.system("pgrep pigpiod > /dev/null") != 0:
    print("Starting pigpiod daemon...")
    os.system("sudo pigpiod")
    time.sleep(1)

PC_VIDEO_IP = os.getenv("PC_VIDEO_IP", "172.20.10.2")
VIDEO_PORT = int(os.getenv("VIDEO_PORT", "8000"))

video_command = [
    "rpicam-vid", "-t", "0", "--inline", "--nopreview",
    "--codec", "h264", "--width", "1280", "--height", "720",
    "--framerate", "25", "--shutter", "10000", "--gain", "8.0",
    "--profile", "high", "--denoise", "cdn_off", "--intra", "10",
    "--flush", "--bitrate", "2000000", "-o",
    f"udp://{PC_VIDEO_IP}:{VIDEO_PORT}",
]
video_process = subprocess.Popen(video_command)
print(f"Streaming camera video to udp://{PC_VIDEO_IP}:{VIDEO_PORT}")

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

# --- Ramping Variables ---
target_left = 0.0
target_right = 0.0
current_left = 0.0
current_right = 0.0

ACCEL_RATE = 0.05
MOTOR_TICK = 0.02

# Adjustment Settings
SERVO_SPEED = 0.015
TICK_RATE = 0.01
turret_speed = 0.8
LOW_VOLTAGE_LIMIT = 12.5
VOLTAGE_MULTIPLIER = 3.98
COMM_TIMEOUT = float(os.getenv("COMM_TIMEOUT", "0.5"))


# --- 5. Helper Functions ---
def clamp(value, min_value=-1.0, max_value=1.0):
    return max(min(value, max_value), min_value)


def joystick_ctl(current_yaw):
    if current_yaw > 0.05:
        updated_yaw = (current_yaw / 2.0) + 0.3
    elif current_yaw < -0.05:
        updated_yaw = (current_yaw / 2.0) - 0.3
    else:
        updated_yaw = 0
    return updated_yaw


# --- 6. Background Threads ---
def udp_listener():
    global current_yaw, current_pitch, running, is_game_active
    global target_left, target_right, fire_command, last_packet_time

    while running:
        latest_data = None

        # Drain the socket queue and only process the newest packet.
        while True:
            try:
                data, addr = sock.recvfrom(1024)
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
                # 1. Update Turret (Yaw / Left-Right)
                yaw_power = current_yaw / 4
                if yaw_power >= 0.05:
                    turret.backward(min(abs(yaw_power) * turret_speed, 1.0))
                    turret_moving = True
                elif yaw_power <= -0.05:
                    turret.forward(min(abs(yaw_power) * turret_speed, 1.0))
                    turret_moving = True
                else:
                    if turret_moving:
                        turret.stop()
                        turret_moving = False

                # 2. Update Gun (Pitch / Up-Down)
                if abs(current_pitch) > 0.05:
                    current_servo_val += joystick_ctl(current_pitch) * SERVO_SPEED
                    current_servo_val = max(min(current_servo_val, 0.5), -0.5)
                    gun_servo.value = current_servo_val
                    gun_moving = True
                else:
                    if gun_moving:
                        gun_servo.detach()
                        gun_moving = False

            except Exception as e:
                print(f"Aiming Thread Error Caught: {e}")

            time.sleep(TICK_RATE)


def monitor_battery():
    global running, low_battery_cutoff
    while running and battery_monitor_active:
        try:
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
            # --- Smooth Left Motor ---
            if current_left < target_left:
                current_left = min(current_left + ACCEL_RATE, target_left)
            elif current_left > target_left:
                current_left = max(current_left - ACCEL_RATE, target_left)

            # --- Smooth Right Motor ---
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
print("Threads started successfully!")

# --- 7. Main Loop ---
print("Tank Script Started. PC remote control mode.")

while running:
    try:
        time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down script...")
        running = False
        break

# Clean up hardware before exiting
tank.stop()
turret.stop()
gun_servo.detach()
sock.close()

if video_process.poll() is None:
    video_process.terminate()

# Save final gun position
try:
    with open(SERVO_FILE, "w") as f:
        f.write(str(current_servo_val))
except Exception as e:
    print(f"Failed to save servo position: {e}")
