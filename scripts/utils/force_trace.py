"""Standalone JSONL recorder for manual force-control debugging.

Create one ForceTrace per diagnostic session, passing the output directory,
robot config, FPS, motion scale, release frame count and operator orientation.
The constructor opens a unique file and writes the session settings.

For each arm ("left" or "right"), read_joints() returns the RTDE joint angles
and stores the sampled TCP pose and packet timestamps. sample_grip() tracks
grip values and transitions. Call capture_action() under the same lock as
these updates to associate their snapshots with the next command.

After sending the command, call record(arms) once for both arms. Each arm's
dict must contain a JSON-compatible six-element target [x, y, z, rx, ry, rz]
in its base frame (metres and rotation-vector radians). Include any feedback,
P/D terms or action_pose_samples[arm] to save them alongside the target.
record() computes target_step and writes the frame. Clear previous between
independent motion segments. write() appends a custom JSON-compatible record.
Close trace.file when done (e.g. via an ExitStack callback).
"""

import json
import time
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial.transform import Rotation


class ForceTrace:
    """One JSON line per send_action, with grip samples captured by get_action."""

    def __init__(self, directory, robot_config, fps, scale_factor, release_pose_update_frames, operator_facing):
        directory = Path(directory).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        self.file = NamedTemporaryFile(
            mode="w", encoding="utf-8", buffering=1, delete=False, dir=directory,
            prefix=datetime.now().strftime("force_%Y%m%d_%H%M%S_"), suffix=".jsonl",
        )
        self.frame = 0
        self.previous = {}
        self.grips = {}
        self.action_grips = {}
        self.pose_samples = {}
        self.action_pose_samples = {}
        self.edges = []
        self.action_edges = []
        self.write({
            "type": "session", "started": datetime.now().astimezone().isoformat(),
            "fps": fps, "scale_factor": scale_factor, "pose_reference": robot_config.pose_reference,
            "release_pose_update_frames": release_pose_update_frames, "operator_facing": operator_facing,
            "units": "arm base; position m, rotation vector rad, speed m/s and rad/s, wrench N and Nm",
            "force_mode": {key: getattr(robot_config, key) for key in (
                "kp", "kd", "kp_rot", "kd_rot", "pos_delta", "vel_delta", "rot_error_cutoff_deg",
                "gain_scale", "select_vector", "force_limit",
            )},
        })

    def sample_grip(self, arm, value, active, was_active):
        sample = {"time_ns": time.monotonic_ns(), "value": float(value), "active": bool(active)}
        self.grips[arm] = sample
        if active != was_active:
            self.edges.append({"arm": arm, **sample})

    def read_joints(self, arm, receiver):
        # Bracket both reads: equal controller timestamps indicate the same RTDE packet.
        host_ns = time.monotonic_ns()
        packet_start = receiver.getTimestamp()
        joints = receiver.getActualQ()
        tcp = receiver.getActualTCPPose()
        self.pose_samples[arm] = {
            "read_time_ns": host_ns, "packet_start_s": packet_start, "packet_end_s": receiver.getTimestamp(),
            "actual_q": list(joints), "actual_tcp_base": list(tcp),
        }
        return joints

    def capture_action(self):
        # Called under the same teleop lock as sample_grip and target updates.
        self.action_grips = self.grips.copy()
        self.action_pose_samples = {arm: sample.copy() for arm, sample in self.pose_samples.items()}
        self.action_edges, self.edges = self.edges, []

    def record(self, arms):
        for arm, data in arms.items():
            target = np.asarray(data["target"])
            previous = self.previous.get(arm)
            data["target_step"] = None
            if previous is not None:
                rotation = Rotation.from_rotvec(target[3:]) * Rotation.from_rotvec(previous[3:]).inv()
                data["target_step"] = np.r_[target[:3] - previous[:3], rotation.as_rotvec()].tolist()
            self.previous[arm] = target.copy()
        self.write({"type": "frame", "frame": self.frame, "grip": self.action_grips,
                    "grip_edges": self.action_edges, "arms": arms})
        self.frame += 1

    def write(self, record):
        self.file.write(json.dumps(record, separators=(",", ":")) + "\n")
