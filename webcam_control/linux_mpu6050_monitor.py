import argparse
import json
import math
import socket
import sys
import time

import adafruit_mpu6050
import board
import busio


G_MPS2 = 9.80665
RAD_TO_DEG = 180.0 / math.pi


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read MPU6050 acceleration/gyro values and display estimated pose in real time."
    )
    parser.add_argument("--address", type=lambda value: int(value, 0), default=0x68)
    parser.add_argument("--hz", type=float, default=50.0, help="Display/update rate")
    parser.add_argument("--calibration-seconds", type=float, default=2.0)
    parser.add_argument("--complementary-alpha", type=float, default=0.98)
    parser.add_argument("--accel-deadband", type=float, default=0.12, help="m/s^2 deadband after gravity removal")
    parser.add_argument("--velocity-damping", type=float, default=0.995)
    parser.add_argument("--camera-height-mm", type=float, default=120.0)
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


def accel_angles(accel):
    ax, ay, az = accel
    roll = math.atan2(ay, az)
    pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
    return roll, pitch


def rotate_body_to_world(ax, ay, az, roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    # R = Rz(yaw) * Ry(pitch) * Rx(roll)
    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr

    return (
        r00 * ax + r01 * ay + r02 * az,
        r10 * ax + r11 * ay + r12 * az,
        r20 * ax + r21 * ay + r22 * az,
    )


def deadband(value, threshold):
    if abs(value) < threshold:
        return 0.0
    return value


def clear_screen():
    sys.stdout.write("\033[2J\033[H")


def format_display(accel, gyro, roll, pitch, yaw, velocity, position, temperature, sent_pose):
    ax, ay, az = accel
    gx, gy, gz = gyro
    vx, vy, vz = velocity
    px, py, pz = position
    lines = [
        "MPU6050 realtime monitor",
        "",
        "Raw 6-axis values",
        f"  accel m/s^2 : x={ax:+8.3f}  y={ay:+8.3f}  z={az:+8.3f}",
        f"  gyro  rad/s : x={gx:+8.4f}  y={gy:+8.4f}  z={gz:+8.4f}",
        "",
        "Estimated angle",
        f"  roll ={roll * RAD_TO_DEG:+8.2f} deg",
        f"  pitch={pitch * RAD_TO_DEG:+8.2f} deg",
        f"  yaw  ={yaw * RAD_TO_DEG:+8.2f} deg",
        "",
        "Estimated position from acceleration integration",
        f"  position m : x={px:+8.3f}  y={py:+8.3f}  z={pz:+8.3f}",
        f"  velocity m/s: x={vx:+8.3f}  y={vy:+8.3f}  z={vz:+8.3f}",
        "",
        f"temperature: {temperature:.2f} C",
        f"camera pose UDP: {sent_pose}",
        "",
        "Notes: position is acceleration integration only and will drift. Press Ctrl+C to stop.",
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

    accel = mpu.acceleration
    roll, pitch = accel_angles(accel)
    yaw = 0.0
    velocity = [0.0, 0.0, 0.0]
    position = [0.0, 0.0, 0.0]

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

            accel = mpu.acceleration
            raw_gyro = mpu.gyro
            gyro = tuple(raw_gyro[index] - gyro_bias[index] for index in range(3))
            temperature = mpu.temperature

            accel_roll, accel_pitch = accel_angles(accel)
            alpha = args.complementary_alpha
            roll = alpha * (roll + gyro[0] * dt) + (1.0 - alpha) * accel_roll
            pitch = alpha * (pitch + gyro[1] * dt) + (1.0 - alpha) * accel_pitch
            yaw += gyro[2] * dt
            yaw = (yaw + math.pi) % (2.0 * math.pi) - math.pi

            world_accel = list(rotate_body_to_world(*accel, roll, pitch, yaw))
            world_accel[2] -= G_MPS2
            world_accel = [deadband(value, args.accel_deadband) for value in world_accel]

            for index in range(3):
                velocity[index] = (velocity[index] + world_accel[index] * dt) * args.velocity_damping
                position[index] += velocity[index] * dt

            pitch_deg = pitch * RAD_TO_DEG
            sent_pose = "disabled"
            if udp_sock is not None and udp_target is not None:
                packet = make_pose_packet(args.camera_height_mm, pitch_deg, args.pose_udp_json)
                udp_sock.sendto(packet, udp_target)
                sent_pose = f"{udp_target[0]}:{udp_target[1]} height={args.camera_height_mm:.1f} pitch={pitch_deg:+.2f}"

            clear_screen()
            print(
                format_display(
                    accel,
                    gyro,
                    roll,
                    pitch,
                    yaw,
                    velocity,
                    position,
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
