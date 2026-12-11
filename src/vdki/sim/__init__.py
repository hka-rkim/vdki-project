"""Step 1: render robot "viewports" plus labels with MuJoCo.

    robots.py     load a robot (via robot_descriptions / URDF / SimReady USD) into a neutral viewport-style scene
    grippers.py   load real manufacturer CAD grippers from NVIDIA SimReady Central (Robotiq, OnRobot, SCHUNK)
    sampling.py   random joint angles, mounts (plate/pedestal/pedestal_round/table), tools and camera poses
    render.py     RGB (Filament PBR / classic) + robot/mount mask + depth + 5 semantic keypoints from one camera
    composite.py  fast 0-pixel-drift perspective-matched Poly Haven panorama compositing + 3D shadow transfer
"""

from vdki.sim.render import ViewportRenderer
from vdki.sim.robots import Robot, load_robot
from vdki.sim.sampling import sample_camera, sample_joints, sample_mount, sample_tool

__all__ = ["Robot", "ViewportRenderer", "load_robot", "sample_camera", "sample_joints", "sample_mount", "sample_tool"]
