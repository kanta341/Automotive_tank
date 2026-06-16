import argparse
import json
import math
import socket
import sys
import time

import adafruit_mpu6050
import board
import busio


RAD_TO_DEG = 180.0 / math.pi
AXES = ("x", "y", "z")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read MPU6050 gyro values, filter them, and display integrated angles in real time."
    )
    parser.add_argument("--address", type=lambda value: int(value, 0), default=0x68)
    parser.add_argument("--hz", type=float, default=50.0, help="Display/update rate")
    parser.add_argument("--calibration-seconds", type=float, default=2.0)
    parser.add_argument("--low-pass-alpha", type=float, default=0.85)
    parser.add_argument("--gyro-deadband", type=float, default=0.015, help="rad/s deadband after bias correction")
    parser.add_argument("--camera-height-mm", type=float, default=120.0)
    parser.add_argument(
        "--camera-pitch-axis",
        choices=AXES,
        default="y",
        help="Integrated gyro angle axis to send as camera pitch when pose UDP is enabled.",
    )
    parser.add_argument("--pose-udp-ip", default="", help="Optional PC IP for camera pose UDP updates")
    parser.add_argument("--pose-udp-port", type=int, default=5010)
    parser.add_argument(
        "--pose-udp-json",
        action="store_true",
        help="Send JSON camera pose packets instead of CSV.",
    )
    return parser.parse_args()


def calibrate_gyro(mpu, seconds, hz):
    sample_count = max(1, int(seconds * hz))
    sums = [0.0, 0.0, 0.0]
    print(f"Calibrating gyro for {seconds:.1f}s. Keep the tank still...")
    for _ in range(sample_count):
        gx, gy, gz = mpu.gyro
        sums[0] += gx
        sums[1] += gy
        sums[2] += gz
        time.sleep(1.0 / hz)
    bias = tuple(value / sample_count for value in sums)
    print(
        "Gyro bias rad/s: "
        f"x={bias[0]:+.5f} y={bias[1]:+.5f} z={bias[2]:+.5f}"
    )
    return bias


def deadband(value, threshold):
    if abs(value) < threshold:
        return 0.0
    return value


def clear_screen():
    sys.stdout.write("\033[2J\033[H")


def format_display(raw_gyro, corrected_gyro, filtered_gyro, angles, temperature, sent_pose):
    raw_x, raw_y, raw_z = raw_gyro
    corr_x, corr_y, corr_z = corrected_gyro
    filt_x, filt_y, filt_z = filtered_gyro
    angle_x, angle_y, angle_z = angles
    lines = [
        "MPU6050 gyro realtime monitor",
        "",
        "Raw gyro values",
        f"  raw rad/s      : x={raw_x:+9.5f}  y={raw_y:+9.5f}  z={raw_z:+9.5f}",
        "Preprocessed gyro values",
        f"  bias removed   : x={corr_x:+9.5f}  y={corr_y:+9.5f}  z={corr_z:+9.5f}",
        f"  lowpass+deadband: x={filt_x:+9.5f}  y={filt_y:+9.5f}  z={filt_z:+9.5f}",
        "",
        "Integrated gyro angle",
        f"  x-axis angle={angle_x * RAD_TO_DEG:+9.2f} deg",
        f"  y-axis angle={angle_y * RAD_TO_DEG:+9.2f} deg",
        f"  z-axis angle={angle_z * RAD_TO_DEG:+9.2f} deg",
        "",
        f"temperature: {temperature:.2f} C",
        f"camera pose UDP: {sent_pose}",
        "",
        "Axis guide: x/y/z are the MPU6050 board axes. Match them to roll/pitch/yaw by moving the tank.",
        "Notes: gyro-only angles drift over time. Press Ctrl+C to stop.",
    ]
    return "\n".join(lines)


def make_pose_packet(height_mm, pitch_deg, use_json):
    if use_json:
        return json.dumps({"heightMm": height_mm, "pitchDeg": pitch_deg}).encode("utf-8")
    return f"{height_mm:.1f},{pitch_deg:.3f}".encode("utf-8")


def main():
    args = parse_args()
    hz = max(1.0, args.hz)
    interval = 1.0 / hz

    i2c = busio.I2C(board.SCL, board.SDA)
    mpu = adafruit_mpu6050.MPU6050(i2c, address=args.address)
    gyro_bias = calibrate_gyro(mpu, args.calibration_seconds, hz)

    filtered_gyro = [0.0, 0.0, 0.0]
    angles = [0.0, 0.0, 0.0]
    camera_pitch_index = AXES.index(args.camera_pitch_axis)

    udp_sock = None
    udp_target = None
    if args.pose_udp_ip:
        udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp_target = (args.pose_udp_ip, args.pose_udp_port)

    clear_screen()
    last_time = time.monotonic()
    try:
        while True:
            loop_start = time.monotonic()
            dt = max(1e-4, loop_start - last_time)
            last_time = loop_start

            raw_gyro = mpu.gyro
            temperature = mpu.temperature

            corrected_gyro = []
            for index in range(3):
                corrected = raw_gyro[index] - gyro_bias[index]
                corrected = deadband(corrected, args.gyro_deadband)
                filtered_gyro[index] = (
                    args.low_pass_alpha * filtered_gyro[index]
                    + (1.0 - args.low_pass_alpha) * corrected
                )
                angles[index] += filtered_gyro[index] * dt
                angles[index] = (angles[index] + math.pi) % (2.0 * math.pi) - math.pi
                corrected_gyro.append(corrected)

            camera_pitch_deg = angles[camera_pitch_index] * RAD_TO_DEG
            sent_pose = "disabled"
            if udp_sock is not None and udp_target is not None:
                packet = make_pose_packet(args.camera_height_mm, camera_pitch_deg, args.pose_udp_json)
                udp_sock.sendto(packet, udp_target)
                sent_pose = (
                    f"{udp_target[0]}:{udp_target[1]} "
                    f"height={args.camera_height_mm:.1f} pitch={camera_pitch_deg:+.2f} "
                    f"axis={args.camera_pitch_axis}"
                )

            clear_screen()
            print(
                format_display(
                    raw_gyro,
                    corrected_gyro,
                    filtered_gyro,
                    angles,
                    temperature,
                    sent_pose,
                )
            )

            elapsed = time.monotonic() - loop_start
            if elapsed < interval:
                time.sleep(interval - elapsed)

    except KeyboardInterrupt:
        print("\nStopping MPU6050 monitor.")
    finally:
        if udp_sock is not None:
            udp_sock.close()


if __name__ == "__main__":
    main()
