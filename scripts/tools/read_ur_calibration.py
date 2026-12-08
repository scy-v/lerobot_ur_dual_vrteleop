"""Compare each arm's factory calibration with the configured nominal URDF."""

import argparse
import json
from pathlib import Path
import socket
import struct
import time

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as R
import yaml


PRIMARY_HEADER = struct.Struct(">IB")
KINEMATICS = struct.Struct(">6I24dI")
PRIMARY_PORT = 30011


def read_exact(sock, size, deadline):
    data = bytearray()
    while len(data) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Timed out waiting for KinematicsInfo")
        sock.settimeout(remaining)
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("Controller closed the connection before KinematicsInfo")
        data.extend(chunk)
    return data


def parse_robot_state(data):
    offset = 0
    while offset < len(data):
        size, kind = PRIMARY_HEADER.unpack_from(data, offset)
        if size < PRIMARY_HEADER.size or offset + size > len(data):
            raise ValueError("Invalid Primary subpackage length")
        if kind == 5:  # KinematicsInfo
            if size < PRIMARY_HEADER.size + KINEMATICS.size:
                raise ValueError("Incomplete KinematicsInfo")
            values = KINEMATICS.unpack_from(data, offset + PRIMARY_HEADER.size)
            return {
                "checksum": values[:6],
                "dh_theta_rad": values[6:12],
                "dh_a_m": values[12:18],
                "dh_d_m": values[18:24],
                "dh_alpha_rad": values[24:30],
                "calibration_status": values[30],
            }
        offset += size


def read_calibration(host):
    deadline = time.monotonic() + 10
    with socket.create_connection((host, PRIMARY_PORT), timeout=10) as sock:
        while True:
            size, kind = PRIMARY_HEADER.unpack(read_exact(sock, PRIMARY_HEADER.size, deadline))
            if not PRIMARY_HEADER.size <= size <= 1024 * 1024:
                raise ValueError(f"Invalid Primary packet length {size}")
            data = read_exact(sock, size - PRIMARY_HEADER.size, deadline)
            if kind == 16:  # RobotState
                result = parse_robot_state(data)
                if result is not None:
                    return {"host": host, **result}


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def _axis_transform(axis, angle, distance):
    transform = np.eye(4)
    transform[:3, :3] = R.from_euler("xyz"[axis], angle).as_matrix()
    transform[axis, 3] = distance
    return transform


def joint_origins(calibration):
    theta, a, d, alpha = np.asarray([
        calibration[key] for key in ("dh_theta_rad", "dh_a_m", "dh_d_m", "dh_alpha_rad")
    ])
    if theta.shape != (6,) or not np.isfinite([theta, a, d, alpha]).all():
        raise ValueError("Expected six finite DH parameter sets")
    if a[-1] != 0 or alpha[-1] != 0:
        raise ValueError("Unexpected final DH transform for UR tool0")

    active = [_axis_transform(2, angle, length) for angle, length in zip(theta, d)]
    passive = [_axis_transform(0, angle, length) for angle, length in zip(alpha, a)]
    # UR's correctChain: re-anchor the upper-arm and forearm frames on the links.
    # Raw DH origins can lie hundreds of metres away for almost parallel axes.
    for i in (1, 2):
        if active[i][2, 3] == 0:
            continue
        next_axis = active[i] @ passive[i]
        direction = next_axis[:3, 2]
        travel = -next_axis[2, 3] / direction[2]
        intersection = next_axis[:3, 3] + travel * direction
        angle = np.arctan2(intersection[1], intersection[0]) - np.pi
        active[i] = _axis_transform(2, angle, 0)
        passive[i][:3, 3] = [-np.linalg.norm(intersection), 0, 0]
        passive[i][:3, :3] = R.from_euler("z", theta[i] - angle).as_matrix() @ passive[i][:3, :3]
        active[i + 1][2, 3] -= travel

    return [active[0]] + [passive[i - 1] @ active[i] for i in range(1, 6)]


def format_xyz(millimetres):
    return "(" + ", ".join(f"{0.0 if abs(v) < 0.0005 else v:8.3f}" for v in millimetres) + ")"


def arm_table(root, side, calibration):
    labels = [f"J{i} {name.replace('_', ' ').capitalize()}" for i, name in enumerate(JOINTS, 1)]
    lines = [
        f"{side.capitalize()} arm ({calibration['host']})",
        f"{'Joint':<18}  {'Nominal XYZ [mm]':<30}  {'Calibrated XYZ [mm]':<30}  "
        f"{'Distance [mm]':>13}  {'Angle [deg]':>11}",
    ]
    distances = []
    for i, (name, transform) in enumerate(zip(JOINTS, joint_origins(calibration))):
        joint = f"{side}_{name}_joint"
        origin = root.find(f"joint[@name='{joint}'][@type='revolute']/origin")
        if origin is None:
            raise ValueError(f"Missing joint origin in nominal URDF: {joint}")
        xyz = np.array(origin.get("xyz", "0 0 0").split(), dtype=float) * 1000
        rpy = np.array(origin.get("rpy", "0 0 0").split(), dtype=float)
        position = transform[:3, 3] * 1000
        distance = np.linalg.norm(position - xyz)
        relative = R.from_euler("xyz", rpy).inv() * R.from_matrix(transform[:3, :3])
        angle = np.degrees(relative.magnitude())
        angle_text = "<0.0001" if angle < 0.0001 else f"{angle:.4f}"
        lines.append(f"{labels[i]:<18}  {format_xyz(xyz)}  {format_xyz(position)}  {distance:13.3f}  {angle_text:>11}")
        distances.append(distance)
    largest = int(np.argmax(distances))
    lines.append(f"Largest position difference: {labels[largest]} ({distances[largest]:.3f} mm)")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config/cfg.yaml")
    parser.add_argument("--output", type=Path, help="Save calibration JSON to this file")
    args = parser.parse_args()
    record = yaml.safe_load(args.config.read_text())["record"]
    robot = record["robot"]
    data = {}
    for side in ("left", "right"):
        host = robot[f"{side}_robot_ip"]
        try:
            data[side] = read_calibration(host)
        except (OSError, ValueError, struct.error) as exc:
            parser.exit(1, f"{side} ({host}:{PRIMARY_PORT}): {exc}\n")
    try:
        if args.output:
            result = json.dumps(data, indent=2, allow_nan=False)
            args.output.write_text(result + "\n", encoding="utf-8")
        else:
            path = Path(__file__).resolve().parents[2] / record["teleop"]["placo"]["robot_urdf_path"]
            root = ET.parse(path).getroot()
            tables = [arm_table(root, side, calibration) for side, calibration in data.items()]
            print(f"Nominal model: {path.name}", *tables, sep="\n\n")
            print("\nEach joint pose is relative to its parent link. Distance is the separation between the two origins. Angle is the relative rotation between the two frames.")
    except (OSError, ValueError, ET.ParseError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
