"""Sonic / similar BVH loader for GMR.

Sonic captures differ from LAFAN1 in joint naming (LeftLeg/LeftShin), foot
channels, and facing after the shared y-up→z-up map. Use with
`src_human='bvh_sonic'` IK configs (e.g. `bvh_sonic_adam_sp.json`).
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

import general_motion_retargeting.utils.lafan_vendor.utils as utils
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh

# After y-up→z-up, Sonic forward is ≈ +Y. Matching SOMA-Retarget adam_sp CSV
# (same clips) needs yaw=0: root orient error ~2–4°. ±90° rotates the whole
# robot vs SOMA by ~90° while joint error stays similar (joints are local).
SONIC_YAW_DEG = 0.0
DEFAULT_HUMAN_HEIGHT = 1.75


def alias_leg_bones(result):
    """Map Sonic LeftLeg/LeftShin naming onto LAFAN/mocap IK keys.

    Sonic: LeftLeg→LeftShin→LeftFoot. GMR IK configs expect
    LeftUpLeg→LeftLeg→LeftFootMod. No-op when LAFAN names already exist.
    """
    if "LeftShin" in result and "LeftUpLeg" not in result and "LeftLeg" in result:
        result["LeftUpLeg"] = result["LeftLeg"]
        result["LeftLeg"] = result["LeftShin"]
    if "RightShin" in result and "RightUpLeg" not in result and "RightLeg" in result:
        result["RightUpLeg"] = result["RightLeg"]
        result["RightLeg"] = result["RightShin"]


def yaw_frames_z(frames, yaw_deg):
    """Rotate all body poses by yaw about world Z (degrees)."""
    if abs(yaw_deg) < 1e-9 or not frames:
        return frames
    Rz = R.from_euler("z", yaw_deg, degrees=True)
    M = Rz.as_matrix()
    out = []
    for frame in frames:
        new_frame = {}
        for name, (pos, quat) in frame.items():
            pos2 = M @ np.asarray(pos, dtype=float)
            quat2 = (Rz * R.from_quat(quat, scalar_first=True)).as_quat(scalar_first=True)
            new_frame[name] = [pos2, quat2]
        out.append(new_frame)
    return out


def _synthesize_foot_mod(result):
    """Foot position from LeftFoot; orientation from toe when available.

    Matches LAFAN's LeftFootMod = (LeftFoot.pos, LeftToe.quat), which gives a
    more stable foot-forward frame than using LeftFoot's local axes alone.
    """
    toe_l = "LeftToeBase" if "LeftToeBase" in result else ("LeftToe" if "LeftToe" in result else None)
    toe_r = "RightToeBase" if "RightToeBase" in result else ("RightToe" if "RightToe" in result else None)
    q_l = result[toe_l][1] if toe_l else result["LeftFoot"][1]
    q_r = result[toe_r][1] if toe_r else result["RightFoot"][1]
    result["LeftFootMod"] = [result["LeftFoot"][0], q_l]
    result["RightFootMod"] = [result["RightFoot"][0], q_r]


def load_bvh_file(bvh_file, human_height=DEFAULT_HUMAN_HEIGHT, yaw_deg=SONIC_YAW_DEG):
    """Load a Sonic-style BVH into GMR human frames.

    Returns
    -------
    frames : list[dict]
        Each frame maps bone name -> [position (m), quat wxyz].
    human_height : float
        Height hint for IK scale (meters).
    """
    data = read_bvh(bvh_file)
    global_data = utils.quat_fk(data.quats, data.pos, data.parents)

    # y-up BVH -> z-up retarget space (same as other BVH pipelines here).
    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)
    position_scale = 1.0 / 100.0  # cm -> m

    frames = []
    for frame in range(data.pos.shape[0]):
        result = {}
        for i, bone in enumerate(data.bones):
            orientation = utils.quat_mul(rotation_quat, global_data[0][frame, i])
            position = global_data[1][frame, i] @ rotation_matrix.T * position_scale
            result[bone] = [position, orientation]
        _synthesize_foot_mod(result)
        alias_leg_bones(result)
        frames.append(result)

    frames = yaw_frames_z(frames, yaw_deg)
    return frames, human_height
