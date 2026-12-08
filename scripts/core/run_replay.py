import time
import yaml
import logging
logging.basicConfig(level=logging.WARNING, format="%(message)s")
from pathlib import Path
from typing import Dict, Any
from lerobot_robot_ur import URConfig, UR
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.robot_utils import busy_wait
from lerobot_robot_ur.ur import TCP_AXES
from scripts.utils.dataset_utils import episode_rows

class ReplayConfig:
    def __init__(self, cfg: Dict[str, Any]):
        self.robot_settings = cfg["robot"]

        # global config
        self.dataset_name: str = cfg["dataset_name"]
        self.control_space = cfg.get("control_space", "auto")
        self.episode_idx: int = cfg.get("episode_idx", 0)
        self.debug: bool = cfg.get("debug", False)


def resolve_replay_mode(names, recorded_mode, requested_mode):
    fields = set(names)
    joint = set(UR.action_names("joint"))
    pose = set(UR.action_names("cartesian"))
    force = pose | {"left_grip_active", "right_grip_active"}  # Earlier 16-field recordings.
    delta = {f"{arm}_ee_delta_{axis}" for arm in ("left", "right") for axis in TCP_AXES}
    legacy = fields == joint | delta
    if len(fields) != len(names) or (not legacy and fields not in (joint, pose, force)):
        raise ValueError("Unrecognized UR action fields in dataset.")
    if recorded_mode is not None and requested_mode not in ("auto", recorded_mode):
        raise ValueError(f"Dataset was recorded in {recorded_mode}; replay requested {requested_mode}.")
    mode = recorded_mode if recorded_mode is not None else requested_mode
    if mode == "auto":
        if fields not in (joint, force):
            raise ValueError("Missing recorded control_space. Set replay.control_space to the recording mode.")
        mode = "joint" if fields == joint else "force"
    expected = set(UR.action_names(mode))
    if not legacy and fields != expected and not (mode == "force" and fields == force):
        raise ValueError(f"Dataset action fields do not match {mode} control.")
    return mode, legacy


def run_replay(replay_cfg: ReplayConfig):
    dataset = LeRobotDataset(replay_cfg.dataset_name, episodes=[replay_cfg.episode_idx])
    names = dataset.features["action"]["names"]
    mode, legacy = resolve_replay_mode(names, dataset.meta.info.get("control_space"), replay_cfg.control_space)
    actions = dataset.hf_dataset.select_columns("action").select(episode_rows(dataset, replay_cfg.episode_idx))

    robot_config = URConfig.from_robot_settings(
        replay_cfg.robot_settings,
        debug=replay_cfg.debug,
        control_space=mode,
        pose_reference=dataset.meta.info.get("pose_reference", "tcp"),
    )

    robot = UR(robot_config)
    if robot_config.pose_reference not in ("ee", "tcp"):
        raise ValueError("Unknown pose_reference in dataset metadata.")
    try:
        robot.connect()
        for row in actions:
            t0 = time.perf_counter()
            action = dict(zip(names, map(float, row["action"]), strict=True))
            if "left_grip_active" in action:
                for arm in ("left", "right"):
                    action.pop(f"{arm}_grip_active")
            if legacy and mode != "joint" and not robot.cfg.debug:
                for arm in ("left", "right"):
                    delta = [action[f"{arm}_ee_delta_{axis}"] for axis in TCP_AXES]
                    current = robot.arm[f"{arm}_rtde_r"].getActualTCPPose()
                    target = robot.apply_delta_pose(current, delta)
                    for axis, value in zip(TCP_AXES, target):
                        action[f"{arm}_target_tcp_pose.{axis}"] = value
            robot.send_action(action)
            busy_wait(1.0 / dataset.fps - (time.perf_counter() - t0))
    finally:
        robot.disconnect()


def main():
    parent_path = Path(__file__).resolve().parent
    cfg_path = parent_path.parent / "config" / "cfg.yaml"
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)

    replay_cfg = ReplayConfig(cfg["replay"])

    run_replay(replay_cfg)
