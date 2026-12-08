from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from lerobot.robots.config import RobotConfig

@RobotConfig.register_subclass("ur_robot")
@dataclass
class URConfig(RobotConfig):
    use_gripper: bool = True
    gripper_reverse: bool = True
    left_robot_ip: str = "192.168.131.11"
    right_robot_ip: str = "192.168.131.12"
    gain: float = 300
    servo_time: float = 0.017
    lookahead_time: float = 0.1
    left_gripper_port: str = "/dev/ur_left_gripper"
    right_gripper_port: str = "/dev/ur_right_gripper"
    gripper_bin_threshold: float = 0.98
    debug: bool = True
    close_threshold: float | None = None
    control_space: str = "joint"
    left_payload_mass: float = 1.601
    left_payload_cog: list = field(default_factory=lambda: [0.011, -0.002, 0.052])
    right_payload_mass: float = 1.601
    right_payload_cog: list = field(default_factory=lambda: [0.011, -0.002, 0.052])
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    left_gripper_force: int = 20
    right_gripper_force: int = 20
    left_gripper_speed: int | None = None
    right_gripper_speed: int | None = None
    kp: float = 1200
    kd: float = 600
    kp_rot: float = 40
    kd_rot: float = 8
    gain_scale: float = 1.5
    pos_delta: float = 0.3
    vel_delta: float = 4.0
    rot_error_cutoff_deg: float = 90
    select_vector: list[int] = field(default_factory=lambda: [1] * 6)
    force_limit: list[float] = field(default_factory=lambda: [2] * 6)
    pose_reference: str = "ee"  # "tcp" for recordings made before EE target support

    @classmethod
    def from_robot_settings(cls, settings, **overrides):
        # Older replay files store gripper fields and vel_delta directly under robot.
        flat_keys = (
            "left_robot_ip", "right_robot_ip", "servo_time", "lookahead_time", "gain",
            "control_space", "vel_delta", "use_gripper",
            "gripper_reverse", "left_gripper_port", "right_gripper_port",
        )
        options = {key: settings[key] for key in flat_keys if key in settings}
        options.update(settings.get("force_mode", {}))
        options.update(settings.get("gripper", {}))
        for side, payload in settings.get("payload", {}).items():
            for key, value in payload.items():
                options[f"{side}_payload_{key}"] = value
        options.update(overrides)
        return cls(**options)
