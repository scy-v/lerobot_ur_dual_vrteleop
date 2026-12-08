"""Read the RTDE state of both configured UR arms."""

import argparse
from pathlib import Path
import socket
import struct

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


# RTDE protocol v2 output recipe. Every field below is a vector of doubles.
FIELDS = {
    "actual_q": 6, "actual_qd": 6, "target_qdd": 6, "target_moment": 6,
    "actual_TCP_pose": 6, "tcp_offset": 6, "actual_TCP_speed": 6,
    "actual_tool_accelerometer": 3, "actual_TCP_force": 6,
}
HEADER = struct.Struct(">Hc")


def read_state(host):
    # Only negotiate protocol, subscribe to outputs and start streaming.
    # No controller program, input registers or URScript connection is needed.
    with socket.create_connection((host, 30004), timeout=5) as sock, sock.makefile("rb") as stream:
        def send(kind, payload=b""):
            sock.sendall(HEADER.pack(HEADER.size + len(payload), kind) + payload)

        def receive(expected):
            while True:
                header = stream.read(HEADER.size)
                if len(header) != HEADER.size:
                    raise ConnectionError("RTDE closed before a complete header")
                size, kind = HEADER.unpack(header)
                if size < HEADER.size:
                    raise ValueError("Invalid RTDE packet size")
                payload = stream.read(size - HEADER.size)
                if len(payload) != size - HEADER.size:
                    raise ConnectionError("Incomplete RTDE packet")
                if kind == expected:
                    return payload
                if kind != b"M":  # asynchronous RTDE text message
                    raise ValueError(f"Unexpected RTDE response {kind!r}")

        send(b"V", struct.pack(">H", 2))
        if receive(b"V") != bytes([1]):
            raise ValueError("Controller rejected RTDE protocol v2")
        send(b"O", struct.pack(">d", 10) + ",".join(FIELDS).encode("ascii"))
        recipe = receive(b"O")
        types = recipe[1:].decode("ascii").split(",")
        if types != [f"VECTOR{length}D" for length in FIELDS.values()]:
            raise ValueError(f"Controller cannot supply the requested fields: {types}")
        send(b"S")
        if receive(b"S") != bytes([1]):
            raise ValueError("Controller rejected RTDE output streaming")
        sample = receive(b"U")
        if sample[:1] != recipe[:1] or len(sample) != 1 + 8 * sum(FIELDS.values()):
            raise ValueError("Unexpected RTDE data recipe or sample size")
        values = np.frombuffer(sample, dtype=">f8", offset=1)
        if not np.isfinite(values).all():
            raise ValueError("Controller returned non-finite state")
        start = 0
        state = {}
        for name, length in FIELDS.items():
            state[name] = values[start:start + length]
            start += length
        return state


def print_state(arm, ip, state):
    pose, offset = state["actual_TCP_pose"], state["tcp_offset"]
    tcp_rotation = Rotation.from_rotvec(pose[3:])
    ee_rotation = tcp_rotation * Rotation.from_rotvec(offset[3:]).inv()
    ee_position = pose[:3] - ee_rotation.apply(offset[:3])
    print(f"{arm} ({ip})")
    rows = {
        "joint positions [rad]": state["actual_q"],
        "joint velocities [rad/s]": state["actual_qd"],
        "target joint accelerations [rad/s²]": state["target_qdd"],
        "target joint torques [Nm]": state["target_moment"],
        "active TCP pose [m, rotvec rad]": pose,
        "active TCP pose [m, xyz Euler rad]": np.r_[pose[:3], tcp_rotation.as_euler("xyz")],
        "TCP offset [m, rotvec rad]": offset,
        "EE pose [m, rotvec rad]": np.r_[ee_position, ee_rotation.as_rotvec()],
        "EE pose [m, xyz Euler rad]": np.r_[ee_position, ee_rotation.as_euler("xyz")],
        "active TCP speed [m/s, rad/s]": state["actual_TCP_speed"],
        "tool accelerometer [m/s²]": state["actual_tool_accelerometer"],
        "active TCP wrench [N, Nm]": state["actual_TCP_force"],
    }
    for label, values in rows.items():
        print(f"  {label}: {values.tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config/cfg.yaml")
    args = parser.parse_args()
    robot = yaml.safe_load(args.config.read_text())["record"]["robot"]
    for arm in ("left", "right"):
        ip = robot[f"{arm}_robot_ip"]
        try:
            print_state(arm, ip, read_state(ip))
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{arm} ({ip}): {exc}\n")


if __name__ == "__main__":
    main()
