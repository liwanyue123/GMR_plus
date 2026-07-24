#!/usr/bin/env python3
import argparse
import pickle
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.params import ROBOT_XML_DICT

FOOT_BOTTOM_BODIES = ("foot_bottom_left", "foot_bottom_right")
FOOT_CONTACT_GEOMS = ("toe_left", "toe_right")


def _to_wxyz(root_rot: np.ndarray, order: str) -> np.ndarray:
    root_rot = np.asarray(root_rot, dtype=np.float64)
    if root_rot.ndim != 2 or root_rot.shape[1] != 4:
        raise ValueError(f"root_rot must have shape (T, 4), got {root_rot.shape}")

    if order == "xyzw":
        out = root_rot[:, [3, 0, 1, 2]]
    elif order == "wxyz":
        out = root_rot.copy()
    elif order == "auto":
        first_abs_mean = float(np.mean(np.abs(root_rot[:, 0])))
        last_abs_mean = float(np.mean(np.abs(root_rot[:, 3])))
        out = root_rot.copy() if first_abs_mean >= last_abs_mean else root_rot[:, [3, 0, 1, 2]]
        print(f"Auto root_rot order: {'wxyz' if first_abs_mean >= last_abs_mean else 'xyzw'}")
    else:
        raise ValueError(f"Unsupported root_rot order: {order}")

    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    out = np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=1,
    )
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def _apply_yaw_offset(root_pos: np.ndarray, root_rot: np.ndarray, yaw_offset_deg: float):
    if abs(yaw_offset_deg) < 1e-9:
        return root_pos, root_rot

    rad = np.deg2rad(yaw_offset_deg)
    c, s = np.cos(rad), np.sin(rad)
    rot2 = np.array([[c, -s], [s, c]], dtype=np.float64)

    pos = root_pos.copy()
    origin_xy = pos[0, :2].copy()
    pos[:, :2] = (pos[:, :2] - origin_xy) @ rot2.T + origin_xy

    yaw_quat = np.array([np.cos(rad / 2.0), 0.0, 0.0, np.sin(rad / 2.0)], dtype=np.float64)
    yaw_quat = np.broadcast_to(yaw_quat, root_rot.shape)
    return pos, _quat_mul_wxyz(yaw_quat, root_rot)


def _load_motion_dict(path: str) -> dict:
    ext = Path(path).suffix.lower()
    if ext == ".npz":
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}
    if ext == ".pkl":
        with open(path, "rb") as f:
            motion = pickle.load(f)
        if isinstance(motion, dict):
            return motion
        raise TypeError(f"Unsupported pickle content in {path}: {type(motion)}")
    raise ValueError(f"Unsupported motion file '{path}'. Use .pkl or .npz.")


def load_adam_sp_motion(path: str, root_rot_order: str, fps_override: float | None):
    motion = _load_motion_dict(path)

    required = {"root_pos", "root_rot", "dof_pos"}
    missing = required - set(motion.keys())
    if missing:
        raise KeyError(f"Motion file missing keys: {sorted(missing)}")

    root_pos = np.asarray(motion["root_pos"], dtype=np.float64)
    root_rot = _to_wxyz(np.asarray(motion["root_rot"], dtype=np.float64), root_rot_order)
    dof_pos = np.asarray(motion["dof_pos"], dtype=np.float64)

    if root_pos.ndim != 2 or root_pos.shape[1] != 3:
        raise ValueError(f"root_pos must have shape (T, 3), got {root_pos.shape}")
    if dof_pos.ndim != 2:
        raise ValueError(f"dof_pos must have shape (T, N), got {dof_pos.shape}")
    if not (len(root_pos) == len(root_rot) == len(dof_pos)):
        raise ValueError(
            f"Frame count mismatch: root_pos={len(root_pos)}, root_rot={len(root_rot)}, dof_pos={len(dof_pos)}"
        )

    fps = float(fps_override) if fps_override is not None else float(np.asarray(motion.get("fps", 180)).flat[0])
    return root_pos, root_rot, dof_pos, fps


def _geom_lowest_z(model: mj.MjModel, data: mj.MjData, geom_id: int) -> float:
    """World-frame minimum z of a collision geom (box bottom, not center)."""
    pos = data.geom_xpos[geom_id]
    if model.geom_type[geom_id] != mj.mjtGeom.mjGEOM_BOX:
        half = model.geom_size[geom_id]
        return float(pos[2] - half[min(2, len(half) - 1)])

    half = model.geom_size[geom_id]
    rot = data.geom_xmat[geom_id].reshape(3, 3)
    lowest = pos[2]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                corner = pos + rot @ np.array([sx * half[0], sy * half[1], sz * half[2]])
                lowest = min(lowest, float(corner[2]))
    return lowest


def _lowest_foot_z(model: mj.MjModel, data: mj.MjData, root_pos, root_rot, dof_pos) -> float:
    qpos = np.concatenate([root_pos, root_rot, dof_pos], dtype=np.float64)
    data.qpos[:] = qpos
    mj.mj_forward(model, data)
    foot_z = []
    for name in FOOT_CONTACT_GEOMS:
        geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name)
        if geom_id >= 0:
            foot_z.append(_geom_lowest_z(model, data, geom_id))
    if not foot_z:
        for name in FOOT_BOTTOM_BODIES:
            body_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
            if body_id >= 0:
                foot_z.append(float(data.xpos[body_id][2]))
    if not foot_z:
        raise ValueError(
            f"Cannot find foot geoms {FOOT_CONTACT_GEOMS} or bodies {FOOT_BOTTOM_BODIES}."
        )
    return min(foot_z)


def _align_root_to_ground_feet(
    root_pos: np.ndarray,
    root_rot: np.ndarray,
    dof_pos: np.ndarray,
    robot_type: str = "adam_sp",
    per_frame: bool = True,
) -> np.ndarray:
    """Lower root z so the lowest point on toe collision boxes sits on z=0."""
    model = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT[robot_type]))
    data = mj.MjData(model)
    aligned = root_pos.copy()
    if per_frame:
        for i in range(len(aligned)):
            aligned[i, 2] -= _lowest_foot_z(model, data, aligned[i], root_rot[i], dof_pos[i])
        return aligned

    foot_heights = [
        _lowest_foot_z(model, data, aligned[i], root_rot[i], dof_pos[i])
        for i in range(len(aligned))
    ]
    aligned[:, 2] -= float(np.median(foot_heights))
    return aligned


def main():
    parser = argparse.ArgumentParser(description="Play adam_sp retargeted PKL/NPZ motion.")
    parser.add_argument("motion_path", help="Path to retargeted adam_sp .pkl or .npz")
    parser.add_argument(
        "--root-rot-order",
        choices=["xyzw", "wxyz", "auto"],
        default="auto",
        help=(
            "root_rot order in the motion file. "
            "adam_inspire_retargeted/amass PKLs use xyzw; GMR bvh_to_robot saves wxyz. "
            "auto is recommended."
        ),
    )
    parser.add_argument("--fps", type=float, default=None, help="Override playback FPS")
    parser.add_argument(
        "--start-frame",
        type=int,
        default=1,
        help="Start frame. Default 1 skips the often unstable first retargeted frame.",
    )
    parser.add_argument("--yaw-offset-deg", type=float, default=0.0, help="Rotate global heading for playback")
    parser.add_argument("--z-offset", type=float, default=0.0, help="Add extra z offset to root_pos after ground-feet alignment")
    parser.add_argument(
        "--ground-feet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Align foot_bottom to z=0 each frame (fixes floating AMASS playback).",
    )
    parser.add_argument(
        "--ground-feet-global",
        action="store_true",
        default=False,
        help="Use one median z shift for the whole clip instead of per-frame foot grounding.",
    )
    parser.add_argument("--no-rate-limit", action="store_true", default=False, help="Play as fast as possible")
    parser.add_argument(
        "--follow-camera",
        action="store_true",
        default=False,
        help="Lock camera to follow the robot root (default: free camera).",
    )
    args = parser.parse_args()

    root_pos, root_rot, dof_pos, fps = load_adam_sp_motion(
        args.motion_path, args.root_rot_order, args.fps
    )
    root_pos, root_rot = _apply_yaw_offset(root_pos, root_rot, args.yaw_offset_deg)
    if args.ground_feet:
        root_pos = _align_root_to_ground_feet(
            root_pos,
            root_rot,
            dof_pos,
            robot_type="adam_sp",
            per_frame=not args.ground_feet_global,
        )
    root_pos[:, 2] += args.z_offset

    start = max(0, min(len(root_pos) - 1, args.start_frame))
    print(
        f"Playing adam_sp motion: {args.motion_path}\n"
        f"frames={len(root_pos)}, start_frame={start}, fps={fps}, dof_dim={dof_pos.shape[1]}"
    )

    viewer = RobotMotionViewer(
        robot_type="adam_sp",
        motion_fps=fps,
        camera_follow=args.follow_camera,
        record_video=False,
    )
    i = start
    try:
        while viewer.viewer.is_running():
            viewer.step(
                root_pos=root_pos[i],
                root_rot=root_rot[i],
                dof_pos=dof_pos[i],
                rate_limit=not args.no_rate_limit,
                follow_camera=args.follow_camera,
            )
            sys.stdout.write(f"\rframe {i + 1}/{len(root_pos)}")
            sys.stdout.flush()
            i += 1
            if i >= len(root_pos):
                i = start
    finally:
        sys.stdout.write("\n")
        sys.stdout.flush()
        viewer.close()


if __name__ == "__main__":
    main()
