"""OpenArm robot support.

Deliberately empty: import the submodules by their full path, e.g.
``from paradex.robot.openarm.model import ACTUATED_JOINTS``.  Keeping this
package free of re-exports avoids pulling heavy optional dependencies
(pinocchio, mujoco) into every ``paradex.robot`` import.
"""
