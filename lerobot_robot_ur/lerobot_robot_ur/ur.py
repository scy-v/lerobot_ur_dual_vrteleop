from contextlib import ExitStack
import logging
import time
from typing import Any, Callable
import threading
from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface

from lerobot.cameras import make_cameras_from_configs
from lerobot.utils.errors import DeviceNotConnectedError, DeviceAlreadyConnectedError
from lerobot.robots.robot import Robot
import numpy as np
from scipy.spatial.transform import Rotation as R
from pyDHgripper import PGE
from .config_ur import URConfig

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

PAYLOAD_SETTLE_TIME_S = 0.25
FT_ZERO_SETTLE_TIME_S = 0.50
TCP_AXES = ("x", "y", "z", "rx", "ry", "rz")

class UR(Robot):
    config_class = URConfig
    name = "ur"

    def __init__(self, config: URConfig):
        super().__init__(config)
        self.cameras = make_cameras_from_configs(config.cameras)

        self.cfg = config
        self._is_connected = False
        self.arm = {}
        self._gripper_readers = []
        self._gripper_reset_sent = {arm: threading.Event() for arm in ("left", "right")}
        for sent in self._gripper_reset_sent.values():
            sent.set()
        self._left_gripper = None
        self._right_gripper = None
        self._num_joints = 6
        self._left_gripper_position = 1
        self._right_gripper_position = 1
        self._velocity = 0.5 # not used in current version
        self._acceleration = 0.5 # not used in current version
        self._left_last_gripper_position = 1
        self._right_last_gripper_position = 1
        self._force_active = set()
        self.stop_signal = threading.Event()
        
    def connect(self, *, before_gripper_init: Callable[[], None] | None = None) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self.name} is already connected.")

        self.stop_signal.clear()
        # Connect to robot
        self.arm['left_rtde_r'], self.arm['left_rtde_c'] = self._check_ur_connection(self.cfg.left_robot_ip, "left")
        self.arm['right_rtde_r'], self.arm['right_rtde_c'] = self._check_ur_connection(self.cfg.right_robot_ip, "right")
        self.arm["left_rtde_c"].setPayload(self.cfg.left_payload_mass, self.cfg.left_payload_cog)
        self.arm["right_rtde_c"].setPayload(self.cfg.right_payload_mass, self.cfg.right_payload_cog)

        if before_gripper_init is not None:
            before_gripper_init()

        # Initialize gripper
        if self.cfg.use_gripper:
            self._left_gripper = self._check_gripper_connection(
                self.cfg.left_gripper_port, "left",
                self.cfg.left_gripper_force, self.cfg.left_gripper_speed,
            )
            self._right_gripper = self._check_gripper_connection(
                self.cfg.right_gripper_port, "right",
                self.cfg.right_gripper_force, self.cfg.right_gripper_speed,
            )

            # Start gripper state reader
            self._start_update_gripper_state()

        # Connect cameras
        logger.info("\n===== [CAM] Initializing Cameras =====")
        for cam_name, cam in self.cameras.items():
            cam.connect()
            logger.info(f"[CAM] {cam_name} connected successfully.")
        logger.info("===== [CAM] Cameras Initialized Successfully =====\n")

        self.is_connected = True
        logger.info(f"[INFO] {self.name} env initialization completed successfully.\n")

    def reapply_payloads_and_zero_ft_sensors(self) -> None:
        """Reapply both payloads, then zero both F/T sensors."""
        payloads = {
            "left": (self.cfg.left_payload_mass, self.cfg.left_payload_cog),
            "right": (self.cfg.right_payload_mass, self.cfg.right_payload_cog),
        }
        for arm_name, (mass, cog) in payloads.items():
            result = self.arm[f"{arm_name}_rtde_c"].setPayload(mass, cog)
            if isinstance(result, (bool, np.bool_)) and not bool(result):
                raise RuntimeError(f"{arm_name} RTDE setPayload returned False after reset.")
        time.sleep(PAYLOAD_SETTLE_TIME_S)
        for arm_name in payloads:
            result = self.arm[f"{arm_name}_rtde_c"].zeroFtSensor()
            if isinstance(result, (bool, np.bool_)) and not bool(result):
                raise RuntimeError(f"{arm_name} RTDE zeroFtSensor returned False after reset.")
        time.sleep(FT_ZERO_SETTLE_TIME_S)
        logger.info(
            "Reapplied both payloads and zeroed both F/T sensors after reset: "
            "settle_time=%.2f s.",
            PAYLOAD_SETTLE_TIME_S + FT_ZERO_SETTLE_TIME_S,
        )

    def _check_gripper_connection(self, port: str, gripper_name: str, force: int, speed: int | None):
        logger.info(f"\n===== [GRIPPER] Initializing {gripper_name} gripper...")
        gripper = PGE(port)
        try:
            gripper.init_feedback()
            gripper.set_force(force)
            if speed is not None:
                gripper.set_vel(speed)
        except BaseException:
            gripper.ser.close()
            raise
        logger.info("===== [GRIPPER] Gripper initialized successfully.\n")
        return gripper


    def _check_ur_connection(self, robot_ip: str, arm_name: str):
        with ExitStack() as pending:
            receiver = RTDEReceiveInterface(robot_ip)
            pending.callback(receiver.disconnect)
            controller = RTDEControlInterface(robot_ip)
            pending.callback(controller.disconnect)
            if len(receiver.getActualQ()) != self._num_joints:
                raise RuntimeError(f"Invalid joint feedback from {arm_name} UR")
            if self.cfg.control_space == "force" and not self.cfg.debug:
                if controller.forceModeSetGainScaling(self.cfg.gain_scale) is False:
                    raise RuntimeError(f"Failed to set force mode gain scaling on {arm_name} UR")
            pending.pop_all()
        return receiver, controller

    def _start_update_gripper_state(self):
        for update in (self._update_left_gripper_state, self._update_right_gripper_state):
            reader = threading.Thread(target=update, daemon=True)
            reader.start()
            self._gripper_readers.append(reader)

    def reset_grippers(self, open_position):
        if not self.cfg.use_gripper:
            return
        self._left_gripper_position = self._right_gripper_position = open_position
        for sent in self._gripper_reset_sent.values():
            sent.clear()
        for side, sent in self._gripper_reset_sent.items():
            if not sent.wait(timeout=5):
                raise RuntimeError(f"{side} gripper did not send its reset command")

    def _update_left_gripper_state(self):
        self._left_gripper.pos = None
        while not self.stop_signal.is_set():
            reset_pending = not self._gripper_reset_sent["left"].is_set()
            gripper_position = self._left_gripper_position
            if self.cfg.close_threshold is not None:
                gripper_position = 0.0 if gripper_position < self.cfg.close_threshold else 1.0
            else:
                gripper_position = min(max(gripper_position, 0.0), 1.0)
            if self.cfg.gripper_reverse:
                gripper_position = 1 - gripper_position

            if reset_pending or gripper_position != self._left_last_gripper_position:
                for _ in range(4):  
                    self._left_gripper.set_pos(val=int(1000 * gripper_position), blocking=False)
                self._left_last_gripper_position = gripper_position
                if reset_pending:
                    self._gripper_reset_sent["left"].set()

            gripper_pos = self._left_gripper.read_pos() / 1000.0
            if self.cfg.gripper_reverse:
                gripper_pos = 1 - gripper_pos

            self._left_gripper.pos = gripper_pos
            time.sleep(0.01)

    def _update_right_gripper_state(self):
        self._right_gripper.pos = None
        while not self.stop_signal.is_set():
            reset_pending = not self._gripper_reset_sent["right"].is_set()
            gripper_position = self._right_gripper_position
            if self.cfg.close_threshold is not None:
                gripper_position = 0.0 if gripper_position < self.cfg.close_threshold else 1.0
            else:
                gripper_position = min(max(gripper_position, 0.0), 1.0)
            if self.cfg.gripper_reverse:
                gripper_position = 1 - gripper_position

            if reset_pending or gripper_position != self._right_last_gripper_position:
                for _ in range(4):
                    self._right_gripper.set_pos(val=int(1000 * gripper_position), blocking=False) 
                self._right_last_gripper_position = gripper_position
                if reset_pending:
                    self._gripper_reset_sent["right"].set()

            gripper_pos = self._right_gripper.read_pos() / 1000.0
            if self.cfg.gripper_reverse:
                gripper_pos = 1 - gripper_pos

            self._right_gripper.pos = gripper_pos
            time.sleep(0.01)

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {
            **{f"left_joint_{i+1}.pos": float for i in range(self._num_joints)}, # left joint positions
            **{"left_gripper_raw_position": float}, # left gripper raw position
            **{f"right_joint_{i+1}.pos": float for i in range(self._num_joints)}, # right joint positions
            **{"right_gripper_raw_position": float}, # right gripper raw position
            **{"left_gripper_raw_bin": float}, # other gripper state: left gripper raw position bin
            **{"left_gripper_action_bin": float}, # other gripper state: left gripper action command bin
            **{"right_gripper_raw_bin": float}, # other gripper state: right gripper raw position bin
            **{"right_gripper_action_bin": float}, # other gripper state: right gripper action command bin
            **{f"left_joint_{i+1}.vel": float for i in range(self._num_joints)}, # left joint velocities
            **{f"right_joint_{i+1}.vel": float for i in range(self._num_joints)}, # right joint velocities
            **{f"left_joint_{i+1}.acc": float for i in range(self._num_joints)}, # left joint accelerations
            **{f"right_joint_{i+1}.acc": float for i in range(self._num_joints)}, # right joint accelerations
            **{f"left_joint_{i+1}.frc": float for i in range(6)}, # left joint forces
            **{f"right_joint_{i+1}.frc": float for i in range(6)}, # right joint forces
            **{f"left_tcp_pose.{axis}": float for axis in ["x", "y", "z","rx","ry","rz"]}, # left tcp pose
            **{f"right_tcp_pose.{axis}": float for axis in ["x", "y", "z","rx","ry","rz"]}, # right tcp pose
            **{f"left_tcp_vel.{axis}": float for axis in ["x", "y", "z","rx","ry","rz"]}, # left tcp velocity
            **{f"right_tcp_vel.{axis}": float for axis in ["x", "y", "z","rx","ry","rz"]}, # right tcp velocity
            **{f"left_tcp_acc.{axis}": float for axis in ["x", "y", "z"]}, # left tcp acceleration
            **{f"right_tcp_acc.{axis}": float for axis in ["x", "y", "z"]}, # right tcp acceleration
            **{f"left_tcp_frc.{axis}": float for axis in ["x", "y", "z","rx","ry","rz"]}, # left tcp force
            **{f"right_tcp_frc.{axis}": float for axis in ["x", "y", "z","rx","ry","rz"]}, # right tcp force
        }

    @staticmethod
    def action_names(control_space: str) -> list[str]:
        names = []
        for arm in ("left", "right"):
            if control_space == "joint":
                names.extend(f"{arm}_joint_{i}.pos" for i in range(1, 7))
            elif control_space in ("cartesian", "force"):
                names.extend(f"{arm}_target_tcp_pose.{axis}" for axis in TCP_AXES)
            else:
                raise ValueError(f"Unknown UR control space: {control_space}")
            names.append(f"{arm}_gripper_position")
        return names

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(self.action_names(self.cfg.control_space), float)

    def _calculate_force(self, target_pose, current_pose, curr_vel):
        kp, kd = self.cfg.kp, self.cfg.kd
        kp_rot = self.cfg.kp_rot

        # position PD
        diff_p = np.clip(
            np.array(target_pose[:3]) - np.array(current_pose[:3]),
            -self.cfg.pos_delta, self.cfg.pos_delta
        )

        vel_delta = self.cfg.vel_delta
        diff_d = np.clip(-np.array(curr_vel[:3]), -vel_delta, vel_delta)

        force_pos = kp * diff_p + kd * diff_d

        # rotation PD (rotvec)
        r_target = R.from_rotvec(target_pose[3:])
        r_current = R.from_rotvec(current_pose[3:])
        rot_diff = r_target * r_current.inv()

        rotvec = rot_diff.as_rotvec()

        angle = np.linalg.norm(rotvec)
        if angle > np.deg2rad(self.cfg.rot_error_cutoff_deg):
            rotvec = np.zeros(3)

        vel_rot = -np.array(curr_vel[3:])

        torque = rotvec * kp_rot + vel_rot * self.cfg.kd_rot

        return np.concatenate((force_pos, torque))
    
    def apply_delta_pose(self, pose, delta):
        pos = np.array(pose[:3]) + np.array(delta[:3])

        r_current = R.from_rotvec(pose[3:])
        r_delta = R.from_rotvec(delta[3:])
        r_target = (r_delta * r_current).as_rotvec()

        return list(pos) + list(r_target)

    @staticmethod
    def _compose_pose(pose, offset, *, inverse=False):
        rotation = R.from_rotvec(pose[3:])
        offset_rotation = R.from_rotvec(offset[3:])
        if inverse:
            rotation = rotation * offset_rotation.inv()
            position = pose[:3] - rotation.apply(offset[:3])
        else:
            position = pose[:3] + rotation.apply(offset[:3])
            rotation = rotation * offset_rotation
        return np.r_[position, rotation.as_rotvec()]

    @staticmethod
    def _ee_speed(tcp_speed, ee_to_tcp_base):
        velocity = tcp_speed[:3] - np.cross(tcp_speed[3:], ee_to_tcp_base)
        return np.r_[velocity, tcp_speed[3:]]

    @staticmethod
    def _shift_wrench(wrench, new_to_old_base):
        return np.r_[wrench[:3], wrench[3:] + np.cross(new_to_old_base, wrench[:3])]

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if not self.cfg.debug:
            if self.cfg.control_space == "joint":
                joint_positions = [action[f"{arm}_joint_{i+1}.pos"] for arm in ["left", "right"] for i in range(self._num_joints)]

                for idx, arm in enumerate(["left", "right"]):
                    t_start = self.arm[f"{arm}_rtde_c"].initPeriod()
                    self.arm[f"{arm}_rtde_c"].servoJ(joint_positions[idx*self._num_joints:(idx+1)*self._num_joints], self._velocity, self._acceleration, self.cfg.servo_time, self.cfg.lookahead_time, self.cfg.gain)
                    self.arm[f"{arm}_rtde_c"].waitPeriod(t_start)

            elif self.cfg.control_space in ("cartesian", "force"):
                targets = {
                    arm: [action[f"{arm}_target_tcp_pose.{axis}"] for axis in TCP_AXES]
                    for arm in ("left", "right")
                }
                for arm, target in targets.items():
                    controller = self.arm[f"{arm}_rtde_c"]
                    t_start = controller.initPeriod()
                    ee_target = self.cfg.pose_reference == "ee"
                    offset = controller.getTCPOffset() if ee_target else None
                    if self.cfg.control_space == "cartesian":
                        if ee_target:
                            target = self._compose_pose(target, offset).tolist()
                        controller.servoL(target, self._velocity, self._acceleration,
                                          self.cfg.servo_time, self.cfg.lookahead_time, self.cfg.gain)
                    else:
                        receiver = self.arm[f"{arm}_rtde_r"]
                        tcp_pose = receiver.getActualTCPPose()
                        speed = receiver.getActualTCPSpeed()
                        pose = tcp_pose
                        if ee_target:
                            pose = self._compose_pose(tcp_pose, offset, inverse=True)
                            lever = tcp_pose[:3] - pose[:3]
                            speed = self._ee_speed(speed, lever)
                        wrench = self._calculate_force(target, pose, speed)
                        if ee_target:
                            wrench = self._shift_wrench(wrench, -lever)
                        self._force_active.add(arm)
                        controller.forceMode([0.0] * 6, self.cfg.select_vector, wrench, 2, self.cfg.force_limit)
                    controller.waitPeriod(t_start)

        if "left_gripper_position" in action and "right_gripper_position" in action and self.cfg.use_gripper:
            self._left_gripper_position = action["left_gripper_position"]
            self._right_gripper_position = action["right_gripper_position"]

        return action

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        
        # Read joint positions
        left_qpos = self.arm["left_rtde_r"].getActualQ()

        right_qpos = self.arm["right_rtde_r"].getActualQ()
        # Read joint velocities
        left_qd = self.arm["left_rtde_r"].getActualQd()
        right_qd = self.arm["right_rtde_r"].getActualQd()

        # Read joint accelerations
        left_qdd = self.arm["left_rtde_r"].getTargetQdd()
        right_qdd = self.arm["right_rtde_r"].getTargetQdd()

        # Read joint forces
        left_qfrc = self.arm["left_rtde_c"].getJointTorques()
        right_qfrc = self.arm["right_rtde_c"].getJointTorques()

        # Read tcp pose
        left_tcp_pose = self.arm["left_rtde_r"].getActualTCPPose()
        right_tcp_pose = self.arm["right_rtde_r"].getActualTCPPose()
        left_tcp_offset = self.arm["left_rtde_c"].getTCPOffset()
        right_tcp_offset = self.arm["right_rtde_c"].getTCPOffset()
        left_ee_pose = self._compose_pose(left_tcp_pose, left_tcp_offset, inverse=True)
        right_ee_pose = self._compose_pose(right_tcp_pose, right_tcp_offset, inverse=True)


        # Read tcp speed
        left_tcp_vel = self.arm["left_rtde_r"].getActualTCPSpeed()
        right_tcp_vel = self.arm["right_rtde_r"].getActualTCPSpeed()

        # Read tcp acceleration
        left_tcp_acc = self.arm["left_rtde_r"].getActualToolAccelerometer()
        right_tcp_acc = self.arm["right_rtde_r"].getActualToolAccelerometer()

        # Read tcp force
        left_tcp_frc = self.arm["left_rtde_r"].getActualTCPForce()
        right_tcp_frc = self.arm["right_rtde_r"].getActualTCPForce()

        # RTDE speed and wrench refer to the active TCP. Shift their point to tool0;
        # components stay in base axes. Tool accelerometer channels are sensor readings.
        left_lever = left_tcp_pose[:3] - left_ee_pose[:3]
        right_lever = right_tcp_pose[:3] - right_ee_pose[:3]
        left_tcp_vel = self._ee_speed(left_tcp_vel, left_lever)
        right_tcp_vel = self._ee_speed(right_tcp_vel, right_lever)
        left_tcp_frc = self._shift_wrench(left_tcp_frc, left_lever)
        right_tcp_frc = self._shift_wrench(right_tcp_frc, right_lever)

        # Prepare observation dictionary
        obs_dict = {}

        for i in range(len(left_qpos)):
            obs_dict[f"left_joint_{i+1}.pos"] = left_qpos[i]
            obs_dict[f"left_joint_{i+1}.vel"] = left_qd[i]
            obs_dict[f"left_joint_{i+1}.acc"] = left_qdd[i]
            obs_dict[f"left_joint_{i+1}.frc"] = left_qfrc[i]

        for i in range(len(right_qpos)):
            obs_dict[f"right_joint_{i+1}.pos"] = right_qpos[i]
            obs_dict[f"right_joint_{i+1}.vel"] = right_qd[i]
            obs_dict[f"right_joint_{i+1}.acc"] = right_qdd[i]
            obs_dict[f"right_joint_{i+1}.frc"] = right_qfrc[i]

        for i, axis in enumerate(["x", "y", "z","rx","ry","rz"]):
            obs_dict[f"left_tcp_pose.{axis}"] = left_ee_pose[i]
            obs_dict[f"right_tcp_pose.{axis}"] = right_ee_pose[i]
            obs_dict[f"left_tcp_vel.{axis}"] = left_tcp_vel[i]
            obs_dict[f"right_tcp_vel.{axis}"] = right_tcp_vel[i]
            if i < 3: # tcp_acceleration have only 3 axes
                obs_dict[f"left_tcp_acc.{axis}"] = left_tcp_acc[i]
                obs_dict[f"right_tcp_acc.{axis}"] = right_tcp_acc[i]
            obs_dict[f"left_tcp_frc.{axis}"] = left_tcp_frc[i]
            obs_dict[f"right_tcp_frc.{axis}"] = right_tcp_frc[i]

        if self.cfg.use_gripper:
            obs_dict["left_gripper_raw_position"] = self._left_gripper.pos
            obs_dict["left_gripper_action_bin"] = self._left_last_gripper_position
            obs_dict["left_gripper_raw_bin"] = 0 if self._left_gripper.pos <= self.cfg.gripper_bin_threshold else 1
            obs_dict["right_gripper_raw_position"] = self._right_gripper.pos
            obs_dict["right_gripper_action_bin"] = self._right_last_gripper_position
            obs_dict["right_gripper_raw_bin"] = 0 if self._right_gripper.pos <= self.cfg.gripper_bin_threshold else 1
        else:
            obs_dict["left_gripper_raw_position"] = None
            obs_dict["left_gripper_action_bin"] = None
            obs_dict["left_gripper_raw_bin"] = None
            obs_dict["right_gripper_raw_position"] = None
            obs_dict["right_gripper_action_bin"] = None
            obs_dict["right_gripper_raw_bin"] = None

        # Capture images from cameras
        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[cam_key] = cam.read()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {cam_key}: {dt_ms:.1f}ms")

        return obs_dict

    def _stop_arm_force(self, arm):
        if self.arm[f"{arm}_rtde_c"].forceModeStop() is False:
            raise RuntimeError(f"Could not stop force mode on {arm} UR")
        self._force_active.discard(arm)

    def stop_force(self):
        with ExitStack() as stops:
            for arm in tuple(self._force_active):
                stops.callback(self._stop_arm_force, arm)

    def disconnect(self) -> None:
        self.stop_signal.set()
        with ExitStack() as cleanup:
            for gripper in (self._left_gripper, self._right_gripper):
                if gripper is not None:
                    cleanup.callback(gripper.ser.close)
            for reader in self._gripper_readers:
                cleanup.callback(reader.join)
            for cam in self.cameras.values():
                if cam.is_connected:
                    cleanup.callback(cam.disconnect)
            for interface in self.arm.values():
                cleanup.callback(interface.disconnect)
            self.stop_force()
        self._gripper_readers.clear()
        self._left_gripper = self._right_gripper = None
        self.arm.clear()
        self.is_connected = False

    def calibrate(self) -> None:
        pass

    def is_calibrated(self) -> bool:
        return self.is_connected
    
    def configure(self) -> None:
        pass

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @is_connected.setter
    def is_connected(self, value: bool) -> None:
        self._is_connected = value

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
           cam: (self.cameras[cam].height, self.cameras[cam].width, 3) for cam in self.cameras
        }

    @property
    def observation_features(self) -> dict[str, Any]:
        return {**self._motors_ft, **self._cameras_ft}

    @property
    def cameras(self):
        return self._cameras

    @cameras.setter
    def cameras(self, value):
        self._cameras = value

    @property
    def config(self):
        return self._config

    @config.setter
    def config(self, value):
        self._config = value
