"""Static frame conventions that relate a teleop device wrist to a robot wrist.

see https://www.notion.so/Coordinate-system-21fee7e093e98037b92dfc69146158cc)}

How ``DEVICE2WRIST`` is consumed
--------------------------------
``paradex.retargetor.unimanual.Retargetor._compute_wrist_pose`` only ever reads
the rotation block and only ever uses it as a *conjugation*::

    delta_R = D2W[:3,:3].T @ inv(R_human_0) @ R_human @ D2W[:3,:3]

``inv(R_human_0) @ R_human`` is the human body-frame rotation delta written in
**device** coordinates.  Conjugating an operator by ``D2W`` re-expresses it in
**wrist** coordinates, which fixes the operational meaning of the matrix:

* ``D2W[:, i]``  = robot wrist axis ``i``  written in device coordinates.
* ``D2W[i, :]``  = device axis ``i``       written in robot wrist coordinates.

The rows are the easy way to read/author these tables, so every derivation
below is written row by row.

The translation column is **inert on the arm path** -- ``_compute_wrist_pose``
slices ``[:3, :3]``.  Existing xarm entries carry a ``-0.01`` there for
historical reasons; the openarm entries leave it at zero because any real tool
offset belongs in the arm controller / IK, not here.

Device frame: VIVE tracker + MANUS glove
----------------------------------------
``paradex.io.teleop.vive.receiver`` replaces the MANUS wrist with the VIVE
tracker pose (``reparent_frame``) after applying
``_VIVE_TRACKER_TO_WRIST_ROTATION = diag(-1, -1, 1)`` (a 180 deg spin about the
puck's own **Z**; the docstring next to it says "Y", which is wrong).  The mount
is chosen so that the corrected puck frame lines up with the hand frame that
``_reconstruct_hand_orientations`` builds from the MANUS skeleton, namely

    +X_device = radial direction   (pinky knuckle -> index knuckle, thumb side)
    +Y_device = forward direction  (wrist -> middle knuckle -> fingertips)
    +Z_device = palm normal        (pointing OUT of the palm, the way it faces)

For a RIGHT hand held palm-down with the fingers pointing forward that triad is
right-handed.  A LEFT hand is the mirror image, so those same three *physical*
directions form a left-handed triad and no real (right-handed) tracker frame can
carry all three.  Exactly one label has to flip on the left, and the repo's own
MANUS reconstruction settles which: ``_reconstruct_hand_orientations`` builds
``wrist_z = wrist_x x wrist_y = radial x forward``, which is palm-**in** on a
left hand.  So the left device frame is

    +X_device = radial, +Y_device = forward, +Z_device = palm normal INWARD

Why some entries are improper (``det = -1``)
--------------------------------------------
``det(D2W)`` is not free: it equals ``handedness(the physical triad the device
axes form) * handedness(the physical triad the robot axes are asked to match)``.

* **xarm**: both arms are identical robots, so the left tool frame uses the same
  convention as the right (defined off a *right* hand).  Asking a left hand to
  match it needs a genuine reflection, hence ``det(xarm_*_Left) = -1``.  That is
  correct and rig-validated: the robot mirrors the operator.
* **openarm**: the left ``hand_base_link`` frame is itself anatomically mirrored
  (+Y is *ulnar* on the left, *radial* on the right -- see the URDF numbers in
  the openarm block).  The robot side therefore already carries the chirality
  flip, so it cancels the human-side one and ``det(openarm_*_Left) = +1``.
  Copying xarm's -1 onto openarm would double-count the flip and invert two of
  the three left-wrist rotation axes.

Either way the retargetor only ever *conjugates* with these matrices, and
``det(M.T) * det(R) * det(M) = det(R)`` for any orthogonal ``M``, so the
commanded robot rotation is always a proper rotation.

Re-measuring the device frame on the real rig
---------------------------------------------
1. Translate the hand forward without rotating -> the axis that stays constant
   while the fingertips advance is the **forward** direction.
2. Hold the hand palm-down and translate it straight up -> the **palm normal**
   is the axis pointing at the floor.
3. ``radial = forward x palm_normal`` (right hand) closes the triad; verify it
   points from the pinky knuckle toward the index knuckle.
Then edit ``_DEVICE_AXES`` / ``_OPENARM_HAND_AXES`` in the openarm block below --
they are written in terms of these three physical directions, so the matrices
regenerate themselves and stay consistent by construction.
"""

import numpy as np


# ---------------------------------------------------------------------------
# OpenArm v10 + Inspire RH56F1 -- THE ONE BLOCK TO EDIT AFTER RIG VALIDATION
# ---------------------------------------------------------------------------
# Everything below is written in terms of three physical hand directions, so the
# matrices are derived rather than hand-tuned.  To correct the mapping on the
# real rig you only ever edit _DEVICE_AXES or _OPENARM_HAND_AXES.
#
# The three directions, as world vectors for a hand held palm-down with the
# fingers pointing along world +Y.  Note the LEFT hand is the mirror image, so
# its (radial, forward, palm_out) triad is left-handed -- that is the whole
# source of the left/right asymmetry in this file.
_HAND_DIRECTIONS = {
    "Right": {
        "radial": np.array([-1.0, 0.0, 0.0]),   # pinky knuckle -> index knuckle
        "forward": np.array([0.0, 1.0, 0.0]),   # wrist -> middle knuckle -> tips
        "palm_out": np.array([0.0, 0.0, -1.0]),  # the way the palm faces
    },
    "Left": {
        "radial": np.array([1.0, 0.0, 0.0]),
        "forward": np.array([0.0, 1.0, 0.0]),
        "palm_out": np.array([0.0, 0.0, -1.0]),
    },
}


def _axes(side, *names):
    """Stack three named physical directions into a 3x3 of row vectors.

    A leading "-" negates, e.g. ``_axes("Left", "radial", "forward", "-palm_out")``.
    """
    directions = _HAND_DIRECTIONS[side]
    rows = []
    for name in names:
        sign = -1.0 if name.startswith("-") else 1.0
        rows.append(sign * directions[name.lstrip("-")])
    return np.array(rows)


def _build_device2wrist(device_axes, robot_axes):
    """Row i = device axis i expressed in robot wrist coordinates.

    Both arguments are 3x3 stacks of unit row vectors in the same (arbitrary)
    reference frame, so this is just a table of pairwise dot products.  The
    determinant falls out of the two triads' handedness; it is never chosen.
    """
    device2wrist = np.eye(4)
    device2wrist[:3, :3] = np.array(
        [[device @ robot for robot in robot_axes] for device in device_axes]
    )
    return device2wrist


# VIVE puck after the receiver's mount rotation, matching the MANUS wrist
# reconstruction: x = radial, y = forward, z = x cross y (palm-OUT on a right
# hand, palm-IN on a left hand -- see the module docstring).
_DEVICE_AXES = {
    "vive_Right": _axes("Right", "radial", "forward", "palm_out"),
    "vive_Left": _axes("Left", "radial", "forward", "-palm_out"),
    # XSens body model. Its left hand segment frame mirrors in forward rather
    # than in the palm normal; this is the convention the committed xarm_Left
    # entry encodes, and it is reproduced exactly by the assertions in
    # tests/test_openarm_retarget.py.
    "Right": _axes("Right", "radial", "forward", "palm_out"),
    "Left": _axes("Left", "radial", "-forward", "palm_out"),
}

# Robot frame, read off the URDF by forward-kinematics of the RH56F1 hand links
# expressed in ``{side}_hand_base_link``
# (openarm_description/urdf/robot/v10_complete_mujoco.urdf, all joints at zero):
#
#   right hand            middle_tip [ 0.0098,  0.0087, 0.2118]  -> +Z is forward
#                         index_1    [ 0.0007,  0.0344, 0.1355]
#                         little_1   [ 0.0007, -0.0215, 0.1353]  -> +Y is radial
#                         palm_force [ 0.0159, -0.0014, 0.1042]  -> +X is palm-out
#
#   left hand             middle_tip [ 0.0098, -0.0087, 0.2118]  -> +Z is forward
#                         index_1    [ 0.0007, -0.0344, 0.1355]
#                         little_1   [ 0.0007,  0.0211, 0.1353]  -> -Y is radial
#                         palm_force [ 0.0159, -0.0014, 0.1042]  -> +X is palm-out
#
# So +X is palm-out and +Z is forward on both hands, while +Y is radial on the
# right and ULNAR on the left: the left hand_base_link frame is itself
# anatomically mirrored.
_OPENARM_HAND_AXES = {
    "Right": _axes("Right", "palm_out", "radial", "forward"),
    "Left": _axes("Left", "palm_out", "-radial", "forward"),
}

# Resulting matrices (all det = +1; the human-side and robot-side chirality
# flips cancel, unlike xarm -- see the module docstring):
#
#   openarm_vive_Right  [[ 0, 1, 0], [0, 0,  1], [ 1, 0, 0]]
#   openarm_vive_Left   [[ 0,-1, 0], [0, 0,  1], [-1, 0, 0]]
#   openarm_Right       [[ 0, 1, 0], [0, 0,  1], [ 1, 0, 0]]
#   openarm_Left        [[ 0,-1, 0], [0, 0, -1], [ 1, 0, 0]]
#
# Cross-check on the right entry: the xarm tool frame reads
# (+X radial, +Y palm-in, +Z forward), so openarm_vive_Right ==
# xarm_vive_Right @ Rz(-90 deg). Cross-check on the left: feeding the xarm tool
# axes through this same derivation reproduces the committed, rig-validated
# xarm_vive_Left and xarm_Left byte for byte, det = -1 included.
_OPENARM_DEVICE2WRIST = {
    f"openarm_{key}": _build_device2wrist(
        device_axes, _OPENARM_HAND_AXES["Left" if key.endswith("Left") else "Right"]
    )
    for key, device_axes in _DEVICE_AXES.items()
}

# T ^ {Wrist : predefined wrist coordinate} _ {Device Wrist coordinate}
DEVICE2WRIST = {
    "xarm_right":np.array([[1, 0 ,0 ,0],
                     [0, 0, 1, -0.01],
                     [0, -1, 0, 0],
                     [0, 0, 0, 1]]),
    "xarm_Right":np.array([[1, 0 ,0 ,0],
                     [0, 0, 1, -0.01],
                     [0, -1, 0, 0],
                     [0, 0, 0, 1]]),
    "xarm_Left":np.array([[1, 0 ,0 ,0],
                    [0, 0, -1, -0.01],
                    [0, -1, 0, 0],
                    [0, 0, 0, 1]]),
    "xarm_vive_Right":np.array([[1, 0 ,0 ,0],
                     [0, 0, 1, -0.01],
                     [0, -1, 0, 0],
                     [0, 0, 0, 1]]),
    "xarm_vive_Left":np.array([[1, 0 ,0 ,0],
                     [0, 0, 1, -0.01],
                     [0, 1, 0, 0],
                     [0, 0, 0, 1]]),
    # "xarm":np.array([[1/np.sqrt(2), 0, -1/np.sqrt(2),0],[0, 1, 0, 0],[1/np.sqrt(2), 0, 1/np.sqrt(2), 0],[0, 0, 0, 1]]) @ np.array([[1, 0 ,0 ,0],
    #                  [0, 0, 1, -0.01],
    #                  [0, -1, 0, 0],
    #                  [0, 0, 0, 1]]),

    # OpenArm v10 + Inspire RH56F1. Derived from physical hand directions in the
    # block above; see the module docstring for the convention and for how to
    # re-measure it on the rig. All four are proper rotations (det = +1).
    "openarm_vive_Right": _OPENARM_DEVICE2WRIST["openarm_vive_Right"].copy(),
    "openarm_vive_Left": _OPENARM_DEVICE2WRIST["openarm_vive_Left"].copy(),
    "openarm_Right": _OPENARM_DEVICE2WRIST["openarm_Right"].copy(),
    "openarm_Left": _OPENARM_DEVICE2WRIST["openarm_Left"].copy(),


    "franka":np.array([[1, 0 ,0 ,0],
                       [0, 0, 1, 0],
                       [0, -1, 1, 0],
                       [0, 0, 0, 1]]),
    
    "allegro":np.array([[0, 1 ,0 ,0],
                        [0, 0, 1, 0.04], #0.095 0.035
                        [1, 0, 0, 0],
                        [0, 0, 0, 1]]), # fix this to connector latter, This is where connector is from global wrist
        "allegro_v5":np.array([[0, 1 ,0 ,0],
                        [0, 0, 1, 0.04], #0.095 0.035
                        [1, 0, 0, 0],
                        [0, 0, 0, 1]]), 
    "inspire":np.array([[1, 0 ,0 ,0],
                        [0, 0, -1, 0.025],
                        [0, 1, 0, 0],
                        [0, 0, 0, 1]]),
        "kistar":np.array([[1, 0 ,0 ,0],
                        [0, 0, -1, 0.025],
                        [0, 1, 0, 0],
                        [0, 0, 0, 1]]),
    
    "inspire_f1":np.array([[1, 0 ,0 ,0],
                        [0, 0, -1, 0.025],
                        [0, 1, 0, 0],
                        [0, 0, 0, 1]]),

    "wuji":np.eye(4),
    "wuji_direct":np.eye(4),
    "wuji_hybrid":np.eye(4),
    
    "xsens_left":np.array([[1, 0, 0, 0], 
                             [0, -1, 0, 0],
                             [0, 0, -1, 0],
                             [0, 0, 0, 1]]),
    
    "xsens_right":np.array([[1, 0, 0, 0], 
                              [0, -1, 0, 0],
                              [0, 0, -1, 0],
                              [0, 0, 0, 1]]),
}

# T ^ {Global : predefined global coordinate} _ {Device coordinate}
DEVICE2GLOBAL = {
    "xarm":np.array([[1, 0, 0, 0], 
                         [0, 1, 0, 0], 
                         [0, 0, 1, 0],
                         [0, 0, 0, 1]]),
    "franka":np.array([[1, 0, 0, 0],
                         [0, 1, 0, 0],
                         [0, 0, 1, 0],
                         [0, 0, 0, 1]]),
    # OpenArm's robot root ("world") is already the global teleop frame, so this
    # is identity like every other arm. NOTE: Retargetor.device2global is dead
    # code today (assigned, never read) -- this entry only exists so the lookup
    # in Retargetor.__init__ does not KeyError.
    "openarm":np.array([[1, 0, 0, 0],
                         [0, 1, 0, 0],
                         [0, 0, 1, 0],
                         [0, 0, 0, 1]])
}
