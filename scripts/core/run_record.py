from contextlib import ExitStack
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Any
from scripts.utils.dataset_utils import generate_dataset_name, update_dataset_info
from lerobot_robot_ur import URConfig, UR
from lerobot_teleoperator_vr import VRTeleopConfig, VRTeleop
from lerobot.cameras.configs import ColorMode, Cv2Rotation
from lerobot.cameras.realsense.camera_realsense import RealSenseCameraConfig
from lerobot.scripts.lerobot_record import record_loop
from lerobot.processor import make_default_processors
from lerobot.utils.visualization_utils import init_rerun
from lerobot.utils.control_utils import init_keyboard_listener
import shutil
from send2trash import send2trash
import time
import signal
import os
import threading
from rtde_control import RTDEControlInterface
import termios, sys
from xrobotoolkit_teleop.common.xr_client import XrClient
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import hw_to_dataset_features, write_info
from lerobot.utils.control_utils import sanity_check_dataset_robot_compatibility
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")

GRIP_LABELS = ("left_grip_active", "right_grip_active")


class GripLabeledDataset(LeRobotDataset):
    teleop: VRTeleop

    def add_frame(self, frame):
        if GRIP_LABELS[0] in self.features:
            for key, active in zip(GRIP_LABELS, self.teleop.last_action_grips, strict=True):
                frame[key] = np.array([active], dtype=np.uint8)
        super().add_frame(frame)


class RecordConfig:
    def __init__(self, cfg: Dict[str, Any]):
        storage = cfg["storage"]
        task = cfg["task"]
        time = cfg["time"]
        cam = cfg["cameras"]
        robot = cfg["robot"]
        teleop = cfg["teleop"]

        # global config
        self.repo_id: str = cfg["repo_id"]
        self.debug: bool = cfg.get("debug", True)
        self.fps: str = cfg.get("fps", 15)
        self.dataset_path: str = HF_LEROBOT_HOME / self.repo_id
        self.user_info: str = cfg.get("user_notes", None)

        # teleop config
        teleop_robot = teleop["robot"]
        teleop_placo = teleop["placo"]
        teleop_gripper = teleop["gripper"]
        self.scale_factor: list[float] | float = teleop["scale_factor"]
        self.control_mode: str = teleop.get("control_mode", "vrteleop")
        self.operator_facing: str = teleop.get("operator_facing", "same_direction")
        self.release_pose_update_frames = teleop.get("release_pose_update_frames", 1)
        self.R_headset_world: list[float] = teleop["R_headset_world"]
        self.left_robot_ip: str = teleop_robot["left_robot_ip"]
        self.right_robot_ip: str = teleop_robot["right_robot_ip"]
        self.visualize_placo: bool = teleop_placo["visualize_placo"]
        self.teleop_servo_time: float = teleop_placo["servo_time"]
        self.robot_urdf_path: str = teleop_placo["robot_urdf_path"]
        self.trigger_reverse: bool = teleop_gripper["trigger_reverse"]
        self.trigger_threshold: float = teleop_gripper["trigger_threshold"]
        self.close_position: float = teleop_gripper["close_position"]
        self.open_position: float = teleop_gripper["open_position"]

        # robot config
        self.robot_settings = robot
        self.left_robot_ip: str = robot["left_robot_ip"]
        self.right_robot_ip: str = robot["right_robot_ip"]
        self.left_init_joints: list[float] = robot["left_init_joints"]
        self.right_init_joints: list[float] = robot["right_init_joints"]
        self.reset_joint_speed = float(robot.get("reset_joint_speed", 0.525))
        self.reset_joint_acceleration = float(robot.get("reset_joint_acceleration", 0.7))
        self.control_space = robot.get("control_space", "joint")

        # task config
        self.num_episodes: int = task.get("num_episodes", 1)
        self.display: bool = task.get("display", True)
        self.task_description: str = task.get("description", "default task")
        self.resume: bool = task.get("resume", "False")
        self.resume_dataset: str = task["resume_dataset"]

        # time config
        self.episode_time_sec: int = time.get("episode_time_sec", 60)
        self.reset_time_sec: int = time.get("reset_time_sec", 10)
        self.save_meta_period: int = time.get("save_meta_period", time.get("save_mera_period", 1))

        # cameras config
        self.left_wrist_cam_serial: str = cam["left_wrist_cam_serial"]
        self.exterior_cam_serial: str = cam["exterior_cam_serial"]
        self.right_wrist_cam_serial: str = cam["right_wrist_cam_serial"]
        self.width: int = cam["width"]
        self.height: int = cam["height"]

        # storage config
        self.push_to_hub: bool = storage.get("push_to_hub", False)

def handle_incomplete_dataset(dataset_path):
    if dataset_path.exists():
        logging.info(f"====== [WARNING] Detected an incomplete dataset folder: {dataset_path} ======")
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        ans = input(f"Move the entire dataset folder {dataset_path} to trash? [y/N] ").strip().lower()
        if ans == "y":
            logging.info(f"====== [TRASH] Moving folder to trash: {dataset_path} ======")
            send2trash(str(dataset_path))  # send to trash instead of permanent delete
            logging.info("====== [DONE] Incomplete dataset folder moved to trash. ======")
        else:
            logging.info("====== [KEEP] Incomplete dataset folder retained, please check manually. ======")

def listen_xrclient(xr_client: XrClient, events: Dict[str, Any], stop_signal: threading.Event):
    while not stop_signal.is_set():
        if xr_client.get_button_state_by_name("left_menu_button"):
            os.kill(os.getpid(), signal.SIGINT)
            return

        if xr_client.get_button_state_by_name("A"):
            events["exit_early"] = True

        if xr_client.get_button_state_by_name("X"):
            events["rerecord_episode"] = True
            events["exit_early"] = True

        if xr_client.get_button_state_by_name("Y"):
            events["stop_recording"] = True
            events["exit_early"] = True
        time.sleep(0.1)

def ensure_events_flag(events: Dict[str, Any], flag: bool = False):
    events["rerecord_episode"] = flag
    events["exit_early"] = flag

def move_to_init_joints(record_cfg: RecordConfig, robot: UR):
    if record_cfg.debug:
        return
    logging.info(f"Resetting to initial joint positions: {record_cfg.left_init_joints}, {record_cfg.right_init_joints}")
    robot.stop_force()
    for arm in ("left", "right"):
        robot.arm[f"{arm}_rtde_c"].servoStop()
    for arm, joints in (("left", record_cfg.left_init_joints), ("right", record_cfg.right_init_joints)):
        controller = robot.arm[f"{arm}_rtde_c"]
        if not controller.moveJ(joints, record_cfg.reset_joint_speed, record_cfg.reset_joint_acceleration):
            raise RuntimeError(f"Failed to reset {arm} UR to its initial joint positions.")


def zero_ft_after_reset(record_cfg: RecordConfig, robot: UR):
    if not record_cfg.debug:
        time.sleep(0.5)
        robot.reapply_payloads_and_zero_ft_sensors()


def reset_to_init_joints(record_cfg: RecordConfig, robot: UR, teleop: VRTeleop):
    move_to_init_joints(record_cfg, robot)
    teleop.reset_placo_effector()
    robot.reset_grippers(record_cfg.open_position)
    zero_ft_after_reset(record_cfg, robot)


def run_control_loop(robot, **kwargs):
    try:
        record_loop(robot=robot, **kwargs)
    finally:
        robot.stop_force()


def run_record(record_cfg: RecordConfig):
    created_path = None
    session_start = None
    record_seconds = 0.0
    attempts = 0
    info_written = False
    try:
        dataset_name, data_version = generate_dataset_name(record_cfg)

        # Create RealSenseCamera configurations
        left_wrist_image_cfg = RealSenseCameraConfig(serial_number_or_name=record_cfg.left_wrist_cam_serial,
                                        fps=record_cfg.fps,
                                        width=record_cfg.width,
                                        height=record_cfg.height,
                                        color_mode=ColorMode.RGB,
                                        use_depth=False,
                                        rotation=Cv2Rotation.NO_ROTATION)

        right_wrist_image_cfg = RealSenseCameraConfig(serial_number_or_name=record_cfg.right_wrist_cam_serial,
                                        fps=record_cfg.fps,
                                        width=record_cfg.width,
                                        height=record_cfg.height,
                                        color_mode=ColorMode.RGB,
                                        use_depth=False,
                                        rotation=Cv2Rotation.NO_ROTATION)

        exterior_image_cfg = RealSenseCameraConfig(serial_number_or_name=record_cfg.exterior_cam_serial,
                                        fps=record_cfg.fps,
                                        width=record_cfg.width,
                                        height=record_cfg.height,
                                        color_mode=ColorMode.RGB,
                                        use_depth=False,
                                        rotation=Cv2Rotation.NO_ROTATION)

        # Create the robot and teleoperator configurations
        camera_config = {"left_wrist_image": left_wrist_image_cfg, "right_wrist_image": right_wrist_image_cfg, "exterior_image": exterior_image_cfg}
        # Initialize XrClient
        xr_client = XrClient()
        teleop_config = VRTeleopConfig(        
            left_robot_ip=record_cfg.left_robot_ip,
            right_robot_ip=record_cfg.right_robot_ip,
            xr_client=xr_client,
            trigger_reverse=record_cfg.trigger_reverse,
            trigger_threshold=record_cfg.trigger_threshold,
            close_position=record_cfg.close_position,
            open_position=record_cfg.open_position,
            servo_time=record_cfg.teleop_servo_time,
            fps=record_cfg.fps,
            scale_factor=record_cfg.scale_factor,
            R_headset_world=record_cfg.R_headset_world,
            operator_facing=record_cfg.operator_facing,
            release_pose_update_frames=record_cfg.release_pose_update_frames,
            robot_urdf_path=record_cfg.robot_urdf_path,
            visualize_placo=record_cfg.visualize_placo,
            control_space=record_cfg.control_space,
            control_mode=record_cfg.control_mode)
        
        robot_config = URConfig.from_robot_settings(
            record_cfg.robot_settings, cameras=camera_config, debug=record_cfg.debug
        )
        # Initialize the robot and teleoperator
        robot = UR(robot_config)
        teleop = VRTeleop(teleop_config)

        # Configure the dataset features
        action_features = hw_to_dataset_features(robot.action_features, "action")
        obs_features = hw_to_dataset_features(robot.observation_features, "observation", use_video=True)
        dataset_features = {**action_features, **obs_features}
        grip_features = {key: {"dtype": "uint8", "shape": (1,), "names": None} for key in GRIP_LABELS}

        with ExitStack() as resources:
            if record_cfg.resume:
                dataset = GripLabeledDataset(dataset_name)

                if dataset.meta.info.get("pose_reference") != "ee":
                    raise ValueError("Cannot append EE observations to a dataset with a different pose reference.")
                if dataset.meta.info.get("control_space") != record_cfg.control_space:
                    raise ValueError("Cannot resume: recorded control_space is missing or differs from config.")
                if any(key in dataset.features for key in GRIP_LABELS):
                    dataset_features.update(grip_features)
                else:
                    logging.warning("Resuming an older dataset without per-frame grip labels.")
                sanity_check_dataset_robot_compatibility(dataset, robot, record_cfg.fps, dataset_features)
                if robot.cameras:
                    dataset.start_image_writer()
            else:
                # # Create the dataset
                dataset = GripLabeledDataset.create(
                    repo_id=dataset_name,
                    fps=record_cfg.fps,
                    features={**dataset_features, **grip_features},
                    robot_type=robot.name,
                    use_videos=True,
                    image_writer_threads=4,
                )
                created_path = dataset.meta.root
                dataset.meta.info["pose_reference"] = "ee"
                dataset.meta.info["control_space"] = record_cfg.control_space
            dataset.teleop = teleop
            resources.callback(dataset.finalize)
            resources.callback(dataset.stop_image_writer)
            if not record_cfg.resume:
                write_info(dataset.meta.info, dataset.meta.root)
            # Set the episode metadata buffer size to 1, so that each episode is saved immediately
            dataset.meta.metadata_buffer_size = record_cfg.save_meta_period

            # Initialize the keyboard listener and rerun visualization
            keyboard_listener, events = init_keyboard_listener()
            if keyboard_listener is not None:
                resources.callback(keyboard_listener.stop)
            init_rerun(session_name="recording")

            # Create processor
            teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()

            resources.callback(teleop.disconnect)
            resources.callback(robot.disconnect)
            robot.connect(before_gripper_init=lambda: move_to_init_joints(record_cfg, robot))
            robot.reset_grippers(record_cfg.open_position)
            zero_ft_after_reset(record_cfg, robot)
            teleop.connect()
            # listen the xrclient input
            stop_signal = threading.Event()
            listener = threading.Thread(target=listen_xrclient, args=(xr_client, events, stop_signal), daemon=True)
            listener.start()
            resources.callback(listener.join, 1.0)
            resources.callback(stop_signal.set)

            episode_idx = 0
            events["stop_recording"] = False # ensure stop_recording are reset
            ensure_events_flag(events, False) # ensure flags are reset

            session_start = time.perf_counter()
            while episode_idx < record_cfg.num_episodes and not events["stop_recording"]:
                logging.info(f"====== [RECORD] Recording episode {episode_idx + 1} of {record_cfg.num_episodes} ======")
                attempt_start = time.perf_counter()
                attempts += 1
                try:
                    run_control_loop(
                        robot=robot,
                        events=events,
                        fps=record_cfg.fps,
                        teleop=teleop,
                        teleop_action_processor=teleop_action_processor,
                        robot_action_processor=robot_action_processor,
                        robot_observation_processor=robot_observation_processor,
                        dataset=dataset,
                        control_time_s=record_cfg.episode_time_sec,
                        single_task=record_cfg.task_description,
                        display_data=record_cfg.display,
                    )
                finally:
                    episode_record_seconds = time.perf_counter() - attempt_start
                    record_seconds += episode_record_seconds

                if events["rerecord_episode"]:
                    logging.info("Re-recording episode")
                    events["rerecord_episode"] = False
                    events["exit_early"] = False
                    dataset.clear_episode_buffer()
                    reset_to_init_joints(record_cfg, robot, teleop)
                    continue

                if not dataset.episode_buffer or not dataset.episode_buffer["size"]:
                    ensure_events_flag(events, False)
                    continue
                save_start = time.perf_counter()
                dataset.save_episode()
                save_seconds = time.perf_counter() - save_start
                logging.info("Episode %d saved | record=%.2f s | save=%.2f s",
                             episode_idx + 1, episode_record_seconds, save_seconds)

                ensure_events_flag(events, False) # ensure flags are reset

                # Reset the environment if not stopping or re-recording
                if not events["stop_recording"] and (episode_idx < record_cfg.num_episodes - 1 or events["rerecord_episode"]):
                    logging.info("Please press the 'B' button on the VR controller to `reset` the environment.")
                    while not events["stop_recording"] and not xr_client.get_button_state_by_name("B"):
                        time.sleep(0.1)

                    if events["stop_recording"]:
                        break
                    logging.info("====== [RESET] Resetting the environment ======")
                    logging.info("Please press the 'A' button on the VR controller to end the VR reset.")
                    run_control_loop(
                        robot=robot,
                        events=events,
                        fps=record_cfg.fps,
                        teleop=teleop,
                        teleop_action_processor=teleop_action_processor,
                        robot_action_processor=robot_action_processor,
                        robot_observation_processor=robot_observation_processor,
                        control_time_s=record_cfg.reset_time_sec,
                        single_task=record_cfg.task_description,
                        display_data=record_cfg.display,
                    )

                    if events["stop_recording"]:
                        break
                    reset_to_init_joints(record_cfg, robot, teleop)
                    logging.info("Please press the 'B' button on the VR controller to start the `next episode`.")

                    while not events["stop_recording"] and not xr_client.get_button_state_by_name("B"):
                        time.sleep(0.1)

                ensure_events_flag(events, False) # ensure flags are reset
                episode_idx += 1

        update_dataset_info(record_cfg, dataset_name, data_version, record_seconds, time.perf_counter() - session_start, attempts)
        info_written = True
        if record_cfg.push_to_hub:
            dataset.push_to_hub()

    except (Exception, KeyboardInterrupt) as exc:
        total_seconds = time.perf_counter() - session_start if session_start is not None else None
        if isinstance(exc, KeyboardInterrupt):
            logging.info("\n====== [INFO] Recording interrupted by Ctrl+C or the left menu button. ======")
        else:
            logging.info(f"====== [ERROR] {exc} ======")
        if created_path is not None and sys.stdin.isatty():
            handle_incomplete_dataset(created_path)
        if total_seconds is not None and not info_written and dataset.meta.root.exists():
            update_dataset_info(record_cfg, dataset_name, data_version, record_seconds, total_seconds, attempts)
        sys.exit(1)


def main():
    parent_path = Path(__file__).resolve().parent
    cfg_path = parent_path.parent / "config" / "cfg.yaml"
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)

    record_cfg = RecordConfig(cfg["record"])
    run_record(record_cfg)
