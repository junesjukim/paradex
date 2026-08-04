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
right-handed.  For a LEFT hand the same three *physical* directions form a
left-handed triad -- that chirality flip is exactly why the ``*_Left`` entries
below are deliberately improper (``det = -1``); see the openarm block.

Re-measuring the device frame on the real rig
---------------------------------------------
1. Translate the hand forward without rotating -> the axis whose row stays
   constant while the fingertips advance is the **forward** direction.
2. Hold the hand palm-down and translate it straight up -> the **palm normal**
   is the axis pointing at the floor.
3. ``radial = forward x palm_normal`` (right hand) closes the triad; verify it
   points from the pinky knuckle toward the index knuckle.
Then rewrite the three rows of the ``openarm_vive_Right`` block with the robot
axis each of those physical directions corresponds to, and regenerate the
``_Left`` entry with the same ``_mirror_palm_normal`` helper.
"""

import numpy as np


def _mirror_palm_normal(device2wrist):
    """Mirror a right-hand DEVICE2WRIST entry into its left-hand counterpart.

    Negating row 2 flips how the device's **palm-normal** axis maps onto the
    robot wrist, which is the human-side chirality flip described in the module
    docstring.  This reproduces the relation the (rig-validated) xarm VIVE
    entries already satisfy::

        xarm_vive_Left == diag(1, 1, -1) @ xarm_vive_Right

    The result is improper (``det = -1``) on purpose.  It stays safe because the
    retargetor only ever *conjugates* with it:
    ``det(M.T) * det(R) * det(M) = (-1)(+1)(-1) = +1``, so the commanded robot
    rotation is still a proper rotation -- the mirror image of the human's.
    """
    mirrored = np.asarray(device2wrist, dtype=np.float64).copy()
    mirrored[2, :3] = 0.0 + -mirrored[2, :3]  # "0.0 +" clears negative zeros
    return mirrored


def _mirror_forward(device2wrist):
    """Mirror a right-hand DEVICE2WRIST entry the way the XSens path does.

    Negating row 1 flips the device's **forward** axis instead of the palm
    normal.  This reproduces ``xarm_Left == diag(1, -1, 1) @ xarm_Right``, the
    convention the XSens body model needs (its left/right hand segment frames
    mirror differently from the VIVE puck mount).  Also improper by design.
    """
    mirrored = np.asarray(device2wrist, dtype=np.float64).copy()
    mirrored[1, :3] = 0.0 + -mirrored[1, :3]  # "0.0 +" clears negative zeros
    return mirrored


# ---------------------------------------------------------------------------
# OpenArm v10 + Inspire RH56F1 -- THE ONE BLOCK TO EDIT AFTER RIG VALIDATION
# ---------------------------------------------------------------------------
# Robot frame, measured from the URDF by forward-kinematics of the RH56F1 hand
# links expressed in ``{side}_hand_base_link``
# (v10_complete_mujoco.urdf, all joints at zero):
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
# So for BOTH hand_base_link frames:
#     +X_hand = palm normal (out of the palm)
#     +Y_hand = radial for the right hand / ulnar for the left hand
#     +Z_hand = forward (fingertip direction)
# The robot's own left frame therefore already carries a chirality flip in Y,
# which is why the left entry below is the mirrored (improper) counterpart.
#
# Right-hand axis correspondence, row by row (row i = device axis i in wrist
# coordinates), using the device frame from the module docstring:
#
#     row 0: +X_device = radial     ==  +Y_hand  ->  [0, 1, 0]
#     row 1: +Y_device = forward    ==  +Z_hand  ->  [0, 0, 1]
#     row 2: +Z_device = palm-out   ==  +X_hand  ->  [1, 0, 0]
#
# det = +1 (a cyclic axis permutation, i.e. 120 deg about (1,1,1)).
#
# Cross-check against the rig-validated xarm entry: the xarm tool frame reads
# (+X = radial, +Y = -palm-out, +Z = forward), so
# ``openarm_vive_Right == xarm_vive_Right @ Rz(-90 deg)`` -- which is what the
# numbers below evaluate to.
_OPENARM_VIVE_RIGHT = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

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

    # OpenArm v10 + Inspire RH56F1. Derivation lives in the module docstring and
    # in the _OPENARM_VIVE_RIGHT block above. VIVE path: right is proper
    # (det = +1), left is its palm-normal mirror (det = -1), exactly as the
    # xarm_vive_* pair does.
    "openarm_vive_Right": _OPENARM_VIVE_RIGHT.copy(),
    "openarm_vive_Left": _mirror_palm_normal(_OPENARM_VIVE_RIGHT),
    # XSens path: right matches the VIVE right (as xarm_Right matches
    # xarm_vive_Right), left uses the forward mirror (as xarm_Left does).
    "openarm_Right": _OPENARM_VIVE_RIGHT.copy(),
    "openarm_Left": _mirror_forward(_OPENARM_VIVE_RIGHT),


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
