from pyDHgripper import PGE
from pathlib import Path
import yaml

def get_vel(gripper):
    return gripper.write_uart(modbus_high_addr=0x01,
                          modbus_low_addr=0x04,
                          is_set=False)

def run():
    while True:
        side = input("Select gripper (left/right): ").strip().lower()
        if side in ("left", "right"):
            break
        print("Please enter left or right.")

    parent_path = Path(__file__).resolve().parent
    cfg_path = parent_path.parent / "config" / "cfg.yaml"
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)
    settings = cfg["record"]["robot"]["gripper"]
    force = settings[f"{side}_gripper_force"]
    speed = settings[f"{side}_gripper_speed"]
    gripper = PGE(settings[f"{side}_gripper_port"])
    gripper.init_feedback()
    gripper.set_force(force)
    gripper.set_vel(speed)

    while True:
        val = input("enter: ")
        gripper.set_pos(val=int(val), blocking=False)

def main():
    run()


