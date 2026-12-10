"""Step 1: render robot "viewports" plus labels with MuJoCo.

    robots.py     load a robot (via robot_descriptions) into a neutral viewport-style scene
    sampling.py   random joint angles and camera poses
    render.py     RGB + robot mask + depth + 2D keypoints from one camera
"""

from vdki.sim.render import ViewportRenderer
from vdki.sim.robots import Robot, load_robot
from vdki.sim.sampling import sample_camera, sample_joints

__all__ = ["Robot", "ViewportRenderer", "load_robot", "sample_camera", "sample_joints"]
