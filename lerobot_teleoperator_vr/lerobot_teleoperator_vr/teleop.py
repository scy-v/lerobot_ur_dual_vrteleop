#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import ExitStack
import logging
from pathlib import Path
from typing import Any, Dict
import webbrowser
import xml.etree.ElementTree as ET
import yaml
import placo
import time
from lerobot.teleoperators.teleoperator import Teleoperator
from scripts.tools.read_ur_calibration import JOINTS, joint_origins, read_calibration
from .config_teleop import VRTeleopConfig
from rtde_receive import RTDEReceiveInterface
from xrobotoolkit_teleop.common.xr_client import XrClient
from placo_utils.visualization import frame_viz, robot_frame_viz, robot_viz
import threading
from pathlib import Path
from xrobotoolkit_teleop.hardware.interface.universal_robots import CONTROLLER_DEADZONE
import numpy as np
import meshcat.transformations as tf
from xrobotoolkit_teleop.utils.geometry import apply_delta_pose, quat_diff_as_angle_axis
from scipy.spatial.transform import Rotation as R

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)

DEFAULT_MANIPULATOR_CONFIG = {
    "left_arm": {
        "base_link": "left_base",
        "link_name": "left_tcp",
        "pose_source": "left_controller",
        "control_trigger": "left_grip",
        "gripper_trigger": "left_trigger",
    },
    "right_arm": {
        "base_link": "right_base",
        "link_name": "right_tcp",
        "pose_source": "right_controller",
        "control_trigger": "right_grip",
        "gripper_trigger": "right_trigger",
    },
}

def calibrated_urdf(path, left_ip, right_ip):
    root = ET.parse(path).getroot()
    for side, host in (("left", left_ip), ("right", right_ip)):
        try:
            calibration = read_calibration(host)
            if calibration["calibration_status"] != 2:
                raise ValueError(f"Unexpected calibration status {calibration['calibration_status']}")
            for name, transform in zip(JOINTS, joint_origins(calibration)):
                joint_name = f"{side}_{name}_joint"
                joint = root.find(f"joint[@name='{joint_name}'][@type='revolute']")
                if joint is None or joint.find("origin") is None:
                    raise ValueError(f"Missing revolute joint origin for {joint_name} in {path}")
                origin = joint.find("origin")
                rpy = R.from_matrix(transform[:3, :3]).as_euler("xyz")
                origin.set("xyz", " ".join(map(str, transform[:3, 3])))
                origin.set("rpy", " ".join(map(str, rpy)))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot load {side} UR calibration from {host}: {exc}") from exc
        logger.info("Loaded %s UR factory calibration from %s", side, host)
    return ET.tostring(root, encoding="unicode")


class VRTeleop(Teleoperator):
    """
    VR Teleop class for controlling a single robot arm.
    """

    config_class = VRTeleopConfig
    name = "VRTeleop"

    def __init__(self, config: VRTeleopConfig):
        super().__init__(config)
        self.xr_client = config.xr_client
        self.cfg = config
        scale = config.scale_factor
        if isinstance(scale, (int, float)):
            # Legacy scalar configs scaled translation only.
            scale = [scale, scale, scale, 1.0, 1.0, 1.0]
        self._motion_scale = np.asarray(scale, dtype=float)
        if self._motion_scale.shape != (6,) or not np.isfinite(self._motion_scale).all():
            raise ValueError("scale_factor must contain six finite values: x, y, z, rx, ry, rz")
        if type(config.release_pose_update_frames) is not int or config.release_pose_update_frames < 1:
            raise ValueError("release_pose_update_frames must be a positive integer")
        self._arm = {}
        self.effector_task = {}
        self.init_ee_xyz = {}
        if config.control_space not in ("joint", "cartesian", "force"):
            raise ValueError(f"Unsupported control space: {config.control_space}")
        self.target_tcp_pose_base = {}
        self._target_lock = threading.Lock()
        self.init_ee_quat = {}
        self.init_controller_xyz = {}
        self.init_controller_quat = {}
        self._is_connected = False
        self._stop_event = threading.Event()
        self._update_thread = None
        midpoint = (config.open_position + config.close_position) / 2
        self._gripper_cycle = (config.open_position, midpoint, config.close_position, midpoint)
        self.manipulator_config = DEFAULT_MANIPULATOR_CONFIG
        self.controller_config = self.manipulator_config
        rotation = R.from_euler('ZYX', config.R_headset_world, degrees=True)
        if config.operator_facing == "opposite_direction":
            self.controller_config = {
                "left_arm": self.manipulator_config["right_arm"],
                "right_arm": self.manipulator_config["left_arm"],
            }
            rotation = R.from_euler("Z", 180, degrees=True) * rotation
        elif config.operator_facing != "same_direction":
            raise ValueError(f"Unknown operator_facing: {config.operator_facing!r}")
        self.R_headset_world = rotation.as_matrix()
        self.robot_urdf_path = Path(__file__).parents[2] / self.cfg.robot_urdf_path
    
    def _motion_keys(self, side):
        if self.cfg.control_space == "joint":
            return [f"{side}_joint_{i}.pos" for i in range(1, 7)]
        return [f"{side}_target_tcp_pose.{axis}" for axis in ("x", "y", "z", "rx", "ry", "rz")]

    @property
    def action_features(self) -> dict:
        return {
            key: float for side in ("left", "right")
            for key in (*self._motion_keys(side), f"{side}_gripper_position")
        }

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        pass

    def connect(self) -> None:
        self._check_placo_setup()

        # Connect to robot
        self._arm['left_rtde_r'] = self._check_ur_connection(self.cfg.left_robot_ip, "left")
        self._arm['right_rtde_r'] = self._check_ur_connection(self.cfg.right_robot_ip, "right")
        
        # Check End-effector Setup
        self._check_endeffector_setup()

        # Initialize qpos targets
        self._init_qpos()

        # Connect to visualize Placo
        if self.cfg.visualize_placo:
            self._start_placo_visualizer()

        # Start qpos update thread from xrclient
        self._stop_event.clear()
        self._update_thread = threading.Thread(target=self._start_qpos_update, daemon=True)
        self._update_thread.start()

        # Check completed
        self._is_connected = True
        logger.info(f"[INFO] {self.name} env initialization completed successfully.\n")

    def _check_endeffector_setup(self):
        for name, config in self.manipulator_config.items():
            initial_pose = np.eye(4)
            self.effector_task[name] = self.solver.add_frame_task(config["link_name"], initial_pose)
            self.effector_task[name].configure(f"{name}_frame", "soft", 1.0)
            manipulability = self.solver.add_manipulability_task(config["link_name"], "both", 1.0)
            manipulability.configure(f"{name}_manipulability", "soft", 5e-2)

    def _check_placo_setup(self):
        # Placo Setup
        model = calibrated_urdf(self.robot_urdf_path, self.cfg.left_robot_ip, self.cfg.right_robot_ip)
        self.placo_robot = placo.RobotWrapper(str(self.robot_urdf_path), 0, model)
        self.solver = placo.KinematicsSolver(self.placo_robot)
        self.solver.dt = self.cfg.servo_time
        self.solver.mask_fbase(True)
        self.solver.add_kinetic_energy_regularization_task(1e-6)

    def _init_qpos(self):
        left_qpos_init = np.array(self._arm["left_rtde_r"].getActualQ())
        right_qpos_init = np.array(self._arm["right_rtde_r"].getActualQ())

        self.placo_robot.state.q[7:13] = left_qpos_init
        self.placo_robot.state.q[13:19] = right_qpos_init

        self.placo_robot.update_kinematics()
        self._reset_effector_targets()
        self.target_left_q = left_qpos_init.copy()
        self.target_right_q = right_qpos_init.copy()

    def _check_ur_connection(self, robot_ip: str, arm_name: str):
        receiver = RTDEReceiveInterface(robot_ip)
        try:
            if len(receiver.getActualQ()) != 6:
                raise RuntimeError(f"Invalid joint feedback from {arm_name} UR")
        except BaseException:
            receiver.disconnect()
            raise
        return receiver

    def _start_qpos_update(self):
        while not self._stop_event.is_set():
            try:
                start = time.perf_counter()
                with self._target_lock:
                    self._update_robot_qpos_from_xr()
                elapsed = time.perf_counter() - start
                time.sleep(max(0, 1/self.cfg.fps - elapsed))
            except Exception as e:
                logger.error(f"Error in qpos update thread: {e}")

    def _start_placo_visualizer(self):
        left_qpos_init = np.array(self._arm["left_rtde_r"].getActualQ())
        right_qpos_init = np.array(self._arm["right_rtde_r"].getActualQ())

        self.placo_robot.update_kinematics()
        self.placo_vis = robot_viz(self.placo_robot)
        # 7 (base) + 6 (left) + 6 (right)
        self.placo_robot.state.q[7:13] = left_qpos_init
        self.placo_robot.state.q[13:19] = right_qpos_init

        # Automatically open browser window
        time.sleep(0.5)  # Small delay to ensure server is ready
        meshcat_url = self.placo_vis.viewer.url()
        print(f"Automatically opening meshcat at: {meshcat_url}")
        webbrowser.open(meshcat_url)

        self.placo_vis.display(self.placo_robot.state.q)
        for name, config in self.manipulator_config.items():
            robot_frame_viz(self.placo_robot, config["link_name"])
            frame_viz(
                f"vis_target_{name}",
                self.effector_task[name].T_world_frame,
            )

    def _set_effector_target(self, arm_name, target_world):
        self.effector_task[arm_name].T_world_frame = target_world
        if self.cfg.control_space != "joint":
            base_link = self.manipulator_config[arm_name]["base_link"]
            world_base = self.placo_robot.get_T_world_frame(base_link)
            base_target = np.linalg.inv(world_base) @ target_world
            self.target_tcp_pose_base[arm_name] = np.concatenate((
                base_target[:3, 3], R.from_matrix(base_target[:3, :3]).as_rotvec()
            ))

    def _release_target(self, arm_name, current_ee):
        remaining = self._release_updates_remaining[arm_name]
        total = self.cfg.release_pose_update_frames
        if remaining == 1:
            return current_ee
        if remaining == total:
            previous = self.effector_task[arm_name].T_world_frame
            self._release_error[arm_name] = (
                previous[:3, 3] - current_ee[:3, 3],
                R.from_matrix(previous[:3, :3] @ current_ee[:3, :3].T).as_rotvec(),
            )
            return previous

        # Fade the initial world-frame error against fresh feedback each tick.
        fraction = (remaining - 1) / (total - 1)
        weight = fraction**2 * (3 - 2 * fraction)
        translation, rotvec = self._release_error[arm_name]
        target = current_ee.copy()
        target[:3, 3] += weight * translation
        target[:3, :3] = R.from_rotvec(weight * rotvec).as_matrix() @ current_ee[:3, :3]
        return target

    def _update_robot_qpos_from_xr(self):
        for side, joint_slice in (("left", slice(7, 13)), ("right", slice(13, 19))):
            receiver = self._arm[f"{side}_rtde_r"]
            self.placo_robot.state.q[joint_slice] = receiver.getActualQ()

        self.placo_robot.update_kinematics()
        for arm_name, config in self.manipulator_config.items():
            controller = self.controller_config[arm_name]
            xr_grip_val = self.xr_client.get_key_value_by_name(controller["control_trigger"])
            active = xr_grip_val > (1.0 - CONTROLLER_DEADZONE)
            trigger_val = self.xr_client.get_key_value_by_name(controller["gripper_trigger"])
            if self.cfg.trigger_reverse:
                trigger_val = self.cfg.open_position - trigger_val
            pressed = trigger_val < self.cfg.trigger_threshold
            if pressed and not self._trigger_pressed[arm_name]:
                self._gripper_step[arm_name] = (self._gripper_step[arm_name] + 1) % len(self._gripper_cycle)
            self._trigger_pressed[arm_name] = pressed

            if active:
                if self.init_ee_xyz[arm_name] is None:
                    self._release_updates_remaining[arm_name] = self.cfg.release_pose_update_frames
                    # First activation: store current EE pose as initial
                    # Get current EE pose from Placo model based on actual joint angles
                    T_world_ee_current = self.placo_robot.get_T_world_frame(config["link_name"])
                    self.init_ee_xyz[arm_name] = T_world_ee_current[:3, 3].copy()
                    self.init_ee_quat[arm_name] = tf.quaternion_from_matrix(T_world_ee_current)
                    # print(
                    #     f"{arm_name} activated. Current EE xyz: {self.init_ee_xyz[arm_name]}, quat: {self.init_ee_quat[arm_name]}."
                    # )

                xr_pose = self.xr_client.get_pose_by_name(controller["pose_source"])
                delta_xyz, delta_rot_angle_axis = self._process_xr_pose(xr_pose, arm_name)
                target_xyz, target_quat = apply_delta_pose(
                    self.init_ee_xyz[arm_name],
                    self.init_ee_quat[arm_name],
                    delta_xyz,
                    delta_rot_angle_axis,
                )

                target_transform = tf.quaternion_matrix(target_quat)
                target_transform[:3, 3] = target_xyz
                self._set_effector_target(arm_name, target_transform)

            elif self._release_updates_remaining[arm_name] > 0:
                current_ee = self.placo_robot.get_T_world_frame(config["link_name"])
                self._set_effector_target(arm_name, self._release_target(arm_name, current_ee))
                self._release_updates_remaining[arm_name] -= 1
                self.init_ee_xyz[arm_name] = None
                self.init_ee_quat[arm_name] = None
                self.init_controller_xyz[arm_name] = None
                self.init_controller_quat[arm_name] = None

        try:
            if self.cfg.control_space == "joint":
                self.solver.solve(True)
                self.target_left_q = self.placo_robot.state.q[7:13].copy()
                self.target_right_q = self.placo_robot.state.q[13:19].copy()
            if self.cfg.visualize_placo and hasattr(self, "placo_vis"):
                self.placo_vis.display(self.placo_robot.state.q)
                for name, config in self.manipulator_config.items():
                    robot_frame_viz(self.placo_robot, config["link_name"])
                    frame_viz(
                        f"vis_target_{name}",
                        self.effector_task[name].T_world_frame,
                    )

        except RuntimeError as e:
            print(f"IK solver failed: {e}. Returning last known good joint positions.")
        except Exception as e:
            print(f"An unexpected error occurred in IK: {e}. Returning last known good joint positions.")

    def reset_placo_effector(self):
        with self._target_lock:
            self.target_left_q = np.array(self._arm["left_rtde_r"].getActualQ())
            self.target_right_q = np.array(self._arm["right_rtde_r"].getActualQ())
            self.placo_robot.state.q[7:13] = self.target_left_q
            self.placo_robot.state.q[13:19] = self.target_right_q
            self.placo_robot.update_kinematics()
            self._reset_effector_targets()

    def _reset_effector_targets(self):
        self._gripper_step = dict.fromkeys(self.manipulator_config, 0)
        # Require a release before accepting a trigger held across reset.
        self._trigger_pressed = dict.fromkeys(self.manipulator_config, True)
        self._release_updates_remaining = dict.fromkeys(self.manipulator_config, 0)
        self._release_error = {}
        for name, config in self.manipulator_config.items():
            T_world_ee_current = self.placo_robot.get_T_world_frame(config["link_name"])
            self._set_effector_target(name, T_world_ee_current)
            self.init_controller_xyz[name] = None
            self.init_controller_quat[name] = None
            self.init_ee_xyz[name] = None
            self.init_ee_quat[name] = None
            
    def _process_xr_pose(self, xr_pose, arm_name: str):
        """Process the current XR controller pose, similar to MujocoTeleopController."""
        # xr_pose is typically [tx, ty, tz, qx, qy, qz, qw]
        controller_xyz = np.array([xr_pose[0], xr_pose[1], xr_pose[2]])
        controller_quat = np.array(
            [
                xr_pose[6],  # w
                xr_pose[3],  # x
                xr_pose[4],  # y
                xr_pose[5],  # z
            ]
        )
        controller_xyz = self.R_headset_world @ controller_xyz
        R_transform = np.eye(4)
        R_transform[:3, :3] = self.R_headset_world
        R_quat = tf.quaternion_from_matrix(R_transform)
        controller_quat = tf.quaternion_multiply(
            tf.quaternion_multiply(R_quat, controller_quat),
            tf.quaternion_conjugate(R_quat),
        )

        if self.init_controller_xyz[arm_name] is None:
            self.init_controller_xyz[arm_name] = controller_xyz.copy()
            self.init_controller_quat[arm_name] = controller_quat.copy()
            delta_xyz = np.zeros(3)
            delta_rot = np.array([0.0, 0.0, 0.0])  # Angle-axis
        else:
            delta_xyz = (controller_xyz - self.init_controller_xyz[arm_name]) * self._motion_scale[:3]
            delta_rot = quat_diff_as_angle_axis(self.init_controller_quat[arm_name], controller_quat)
            delta_rot *= self._motion_scale[3:]
        return delta_xyz, delta_rot
    
    def calibrate(self) -> None:
        pass

    def configure(self):
        pass

    def get_action(self) -> dict[str, Any]:
        action = {}
        with self._target_lock:
            # Snapshot the mapped arm grips from the same XR update as the targets.
            self.last_action_grips = tuple(
                self.init_ee_xyz[arm] is not None for arm in ("left_arm", "right_arm")
            )
            for side in ("left", "right"):
                if self.cfg.control_space == "joint":
                    target = self.target_left_q if side == "left" else self.target_right_q
                else:
                    target = self.target_tcp_pose_base[f"{side}_arm"]
                action.update(zip(self._motion_keys(side), target))
                action[f"{side}_gripper_position"] = self._gripper_cycle[self._gripper_step[f"{side}_arm"]]
        return action

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        self._stop_event.set()
        if self._update_thread is not None:
            self._update_thread.join()
        with ExitStack() as cleanup:
            for receiver in self._arm.values():
                cleanup.callback(receiver.disconnect)
        self._arm.clear()
        self._is_connected = False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logger = logging.getLogger(__name__)

    class RecordConfig:
        def __init__(self, cfg: Dict[str, Any]):
            teleop = cfg["teleop"]
            robot_cfg = teleop["robot"]
            placo_cfg = teleop["placo"]
            gripper_cfg = teleop["gripper"]            
            
            # global config
            self.fps = cfg["fps"]
            self.scale_factor = teleop["scale_factor"]
            self.R_headset_world = teleop["R_headset_world"]
            self.operator_facing = teleop.get("operator_facing", "same_direction")
            self.release_pose_update_frames = teleop.get("release_pose_update_frames", 1)
            # robot config
            self.left_robot_ip = robot_cfg["left_robot_ip"]
            self.right_robot_ip = robot_cfg["right_robot_ip"]
            # placo config
            self.robot_urdf_path = placo_cfg["robot_urdf_path"]
            self.visualize_placo = placo_cfg.get("visualize_placo", False)
            self.servo_time = placo_cfg.get("servo_time", 0.017)
            # gripper config
            self.trigger_reverse = gripper_cfg["trigger_reverse"]
            self.trigger_threshold = gripper_cfg["trigger_threshold"]
            self.close_position = gripper_cfg["close_position"]
            self.open_position = gripper_cfg["open_position"]

    with open(Path(__file__).resolve().parents[2] / "scripts" / "config" / "cfg.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    record_cfg = RecordConfig(cfg["record"])
    xr_client = XrClient()
    teleop_config = VRTeleopConfig(
        left_robot_ip=record_cfg.left_robot_ip,
        right_robot_ip=record_cfg.right_robot_ip,
        xr_client=xr_client,
        trigger_reverse=record_cfg.trigger_reverse,
        trigger_threshold=record_cfg.trigger_threshold,
        close_position=record_cfg.close_position,
        open_position=record_cfg.open_position,
        servo_time=record_cfg.servo_time,
        fps=record_cfg.fps,
        scale_factor=record_cfg.scale_factor,
        R_headset_world=record_cfg.R_headset_world,
        operator_facing=record_cfg.operator_facing,
        release_pose_update_frames=record_cfg.release_pose_update_frames,
        robot_urdf_path=record_cfg.robot_urdf_path,
        visualize_placo=record_cfg.visualize_placo,
        control_mode="vrteleop",
    )
    teleop = VRTeleop(teleop_config)
    teleop.connect()

    try:
        while True:
            print(teleop.get_action())
            time.sleep(0.01)
    except KeyboardInterrupt:
        teleop.disconnect()
