def main():
    print("""
==================================================
 VR Teleoperation Utilities - Command Reference
==================================================

Core Commands:
  vr-record           Record teleoperation dataset
  vr-replay           Replay a recorded dataset
  vr-visualize        Visualize recorded dataset

Tool Commands:
  tools-check-dataset   Check local dataset information
  tools-robot-state     Read actual joints and Cartesian state of both UR arms
  tools-ur-calibration  Compare nominal and factory-calibrated joint geometry
  tools-check-rs        Retrieve connected RealSense camera serial numbers

Shell Tools:
  map_gripper.sh        Map Gripper Serial Port
  check_master_port.sh  Get the Master Arm's Persistent Serial Identifier

Test Commands:
  test-gripper-ctrl     Choose left or right at the prompt to control that gripper
  test-ur-freedrive     Run UR freedrive command (enter/exit freedrive mode)

--------------------------------------------------
 Tip: Use 'vr-help' anytime to see this summary.
==================================================
""")
