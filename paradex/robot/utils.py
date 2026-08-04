import os

from paradex.utils.path import rsc_path

# The OpenArm v10 description already carries an Inspire RH56F1 on each wrist, so
# every accepted hand_name resolves to the same file.
OPENARM_V10_HAND_NAMES = (None, "inspire_f1", "rh56f1")

def get_robot_urdf_path(arm_name=None, hand_name=None):
    if arm_name == "openarm_v10":
        if hand_name not in OPENARM_V10_HAND_NAMES:
            raise ValueError(
                f"openarm_v10 has no {hand_name!r} variant; "
                f"expected one of {OPENARM_V10_HAND_NAMES}"
            )
        # Canonical bimanual v10 model: relative STL mesh paths, loads in
        # pinocchio, yourdfpy and MuJoCo.  See paradex/robot/openarm/model.py.
        return os.path.join(
            rsc_path, "robot", "openarm_v10", "urdf", "robot", "v10_complete_mujoco.urdf"
        )

    if arm_name == "openarm":
        if hand_name is None:
            return os.path.join(rsc_path, "robot", "openarm", "openarm_bimanual.urdf")
        elif hand_name == "inspire_f1":
            return os.path.join(rsc_path, "robot", "openarm", "openarm_rh56f1.urdf")
    if arm_name == None:
        return os.path.join(rsc_path, "robot", hand_name+"_float.urdf")
    
    if hand_name == None:
        return os.path.join(rsc_path, "robot", "xarm", arm_name+"_new.urdf")
    
    if hand_name == "inspire_f1":
        return os.path.join(rsc_path, "robot", f"{arm_name}_{hand_name}_right.urdf")
    
    return os.path.join(rsc_path, "robot", f"{arm_name}_{hand_name}.urdf")