#!/usr/bin/env python3
"""Pack BVH human skeleton + retargeted robot motion into one multimodal npz.

Dictionary-style keys so training can select modalities, e.g.::

    d = np.load("xxx.npz", allow_pickle=True)
    robot_dof = d["robot_dof_pos"]
    human_pos = d["human_joint_pos"]
    root_lin_vel = d["robot_root_lin_vel"]

Robot velocities are always computed by central finite differences from qpos
(``qvel_from_qpos_central``). IK/MuJoCo ``qvel`` from a single-frame solve is
not meaningful (typically zeros).
"""
from __future__ import annotations

import argparse
import io
import contextlib
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

# Allow `python scripts/pack_multimodal_motion.py` from repo root.
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.motion_retarget import qvel_from_qpos_central
from general_motion_retargeting.utils.lafan1 import load_bvh_file
from scripts.bvh_to_robot import (
    format_to_loader_and_src,
    filter_synthesized_keys,
    retarget_frames,
    infer_fps_from_bvh_frame_time,
)
from scripts.fit_ik_offsets_from_gt_csv import _robot_joint_names


def _order_joint_names(names):
    preferred = [
        "Hips",
        "Spine",
        "Spine1",
        "Spine2",
        "Neck",
        "Head",
        "HeadEnd",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "LeftFootMod",
        "LeftToeBase",
        "RightUpLeg",
        "RightLeg",
        "RightFoot",
        "RightFootMod",
        "RightToeBase",
        "LeftArm",
        "LeftForeArm",
        "LeftHand",
        "RightArm",
        "RightForeArm",
        "RightHand",
    ]
    names = list(names)
    return [n for n in preferred if n in names] + [n for n in names if n not in preferred]


def _quat_wxyz_ang_vel(quat_wxyz: np.ndarray, fps: float) -> np.ndarray:
    """Angular velocity (T,3) in world frame from wxyz quaternions via finite diff."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    T = q.shape[0]
    # Enforce hemisphere continuity.
    for t in range(1, T):
        if np.dot(q[t], q[t - 1]) < 0:
            q[t] = -q[t]
    ang = np.zeros((T, 3), dtype=np.float64)
    if T == 1:
        return ang
    dt = 1.0 / float(fps)
    r = R.from_quat(q, scalar_first=True)
    # Midpoint diffs then pad ends.
    rel = r[:-1].inv() * r[1:]
    w = rel.as_rotvec() / dt
    ang[0] = w[0]
    ang[-1] = w[-1]
    if T > 2:
        ang[1:-1] = 0.5 * (w[:-1] + w[1:])
    return ang


def _lin_vel_fd(pos: np.ndarray, fps: float) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float64)
    T = pos.shape[0]
    vel = np.zeros_like(pos)
    if T == 1:
        return vel
    dt = 1.0 / float(fps)
    vel[0] = (pos[1] - pos[0]) / dt
    vel[-1] = (pos[-1] - pos[-2]) / dt
    if T > 2:
        vel[1:-1] = (pos[2:] - pos[:-2]) / (2.0 * dt)
    return vel


def pack_one(
    bvh_path: Path,
    robot_npz: Path | None,
    out_path: Path,
    fmt: str = "sonic",
    robot: str = "adam_sp",
    fly: bool = True,
    rerun_retarget: bool = True,
):
    bvh_load_format, gmr_src_human = format_to_loader_and_src(fmt)
    frames, height = load_bvh_file(str(bvh_path), format=bvh_load_format)

    if robot_npz is not None and robot_npz.exists() and not rerun_retarget:
        robot_data = dict(np.load(robot_npz, allow_pickle=True))
        fps = int(np.asarray(robot_data["fps"]).reshape(-1)[0])
        root_pos = np.asarray(robot_data["root_pos"], dtype=np.float64)
        root_quat = np.asarray(robot_data["root_rot"], dtype=np.float64)
        dof_pos = np.asarray(robot_data["dof_pos"], dtype=np.float64)
        T = root_pos.shape[0]
        qpos = np.concatenate([root_pos, root_quat, dof_pos], axis=-1)
        with contextlib.redirect_stdout(io.StringIO()):
            ret = GMR(
                src_human=gmr_src_human,
                tgt_robot=robot,
                actual_human_height=height,
            )
        dof_names = _robot_joint_names(ret.model)
    else:
        fps = int(round(infer_fps_from_bvh_frame_time(str(bvh_path))))
        with contextlib.redirect_stdout(io.StringIO()):
            ret = GMR(
                src_human=gmr_src_human,
                tgt_robot=robot,
                actual_human_height=height,
            )
        frames = filter_synthesized_keys(ret, frames, fmt)
        qpos_list, _qvel_list = retarget_frames(
            ret, frames, no_fly=not fly, show_progress=False
        )
        qpos = np.asarray(qpos_list, dtype=np.float64)
        root_pos = qpos[:, :3]
        root_quat = qpos[:, 3:7]
        dof_pos = qpos[:, 7:]
        T = qpos.shape[0]
        dof_names = _robot_joint_names(ret.model)
        # Reload human frames (filter may have mutated copies)
        frames, height = load_bvh_file(str(bvh_path), format=bvh_load_format)
        frames = frames[:T]

    n = min(len(frames), T)
    frames = frames[:n]
    root_pos = root_pos[:n]
    root_quat = root_quat[:n]
    dof_pos = dof_pos[:n]
    qpos = np.concatenate([root_pos, root_quat, dof_pos], axis=-1)
    qvel = np.asarray(qvel_from_qpos_central(qpos, fps), dtype=np.float64)
    root_lin_vel = qvel[:, :3]
    root_ang_vel = qvel[:, 3:6]
    dof_vel = qvel[:, 6:]

    joint_names = _order_joint_names(frames[0].keys())
    human_pos = np.stack(
        [[fr[name][0] for name in joint_names] for fr in frames], axis=0
    ).astype(np.float64)
    human_quat = np.stack(
        [[fr[name][1] for name in joint_names] for fr in frames], axis=0
    ).astype(np.float64)

    # Human root (Hips) velocities for multimodal completeness.
    hips_idx = joint_names.index("Hips") if "Hips" in joint_names else 0
    human_root_lin_vel = _lin_vel_fd(human_pos[:, hips_idx], fps)
    human_root_ang_vel = _quat_wxyz_ang_vel(human_quat[:, hips_idx], fps)

    ik_human, ik_robot = [], []
    seen = set()
    for table in (ret.ik_match_table1, ret.ik_match_table2):
        for rb, entry in table.items():
            if rb in seen:
                continue
            seen.add(rb)
            ik_robot.append(rb)
            ik_human.append(entry[0])

    payload = {
        "fps": np.asarray([fps], dtype=np.int64),
        "num_frames": np.asarray([n], dtype=np.int64),
        "actual_human_height": np.asarray([height], dtype=np.float64),
        "robot": np.asarray(robot),
        "human_format": np.asarray(fmt),
        "source_bvh": np.asarray(str(bvh_path)),
        "source_robot_npz": np.asarray(
            str(robot_npz) if robot_npz is not None else ""
        ),
        # human
        "human_joint_names": np.asarray(joint_names),
        "human_joint_pos": human_pos,
        "human_joint_quat": human_quat,
        "human_root_lin_vel": human_root_lin_vel,
        "human_root_ang_vel": human_root_ang_vel,
        # robot pose
        "robot_root_pos": root_pos,
        "robot_root_quat": root_quat,
        "robot_dof_pos": dof_pos,
        "robot_dof_names": np.asarray(dof_names),
        # robot velocities (机身线速度 / 角速度 / 关节速度)
        "robot_root_lin_vel": root_lin_vel,
        "robot_root_ang_vel": root_ang_vel,
        "robot_dof_vel": dof_vel,
        # ik map
        "ik_human_names": np.asarray(ik_human),
        "ik_robot_body_names": np.asarray(ik_robot),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    return out_path, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bvh_file",
        type=str,
        default="dataset/selected_sonic/walk_ff_loop_180_R_003__A050.bvh",
    )
    parser.add_argument(
        "--robot_npz",
        type=str,
        default="dataset/selected_sonic_gmr/adam_sp/walk_ff_loop_180_R_003__A050.npz",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="dataset/selected_sonic_multimodal/adam_sp/walk_ff_loop_180_R_003__A050.npz",
    )
    parser.add_argument("--format", default="sonic")
    parser.add_argument("--robot", default="adam_sp")
    parser.add_argument("--fly", action="store_true", default=True)
    parser.add_argument(
        "--rerun_retarget",
        action="store_true",
        default=False,
        help="Ignore --robot_npz and re-run GMR (slow).",
    )
    parser.add_argument(
        "--from_saved_npz",
        action="store_true",
        default=True,
        help="Use existing robot npz poses; velocities via central finite diff (default).",
    )
    args = parser.parse_args()
    # Prefer saved npz unless --rerun_retarget is explicitly set.
    rerun = bool(args.rerun_retarget)
    out, payload = pack_one(
        Path(args.bvh_file),
        Path(args.robot_npz) if args.robot_npz else None,
        Path(args.out),
        fmt=args.format,
        robot=args.robot,
        fly=args.fly,
        rerun_retarget=rerun,
    )
    print(f"Saved {out}")
    print(
        "vel shapes:",
        "root_lin",
        payload["robot_root_lin_vel"].shape,
        "root_ang",
        payload["robot_root_ang_vel"].shape,
        "dof_vel",
        payload["robot_dof_vel"].shape,
    )
    # quick sanity
    d = np.load(out, allow_pickle=True)
    print("keys:", sorted(d.keys()))
    print(
        "robot_root_lin_vel mean|v|",
        float(np.linalg.norm(d["robot_root_lin_vel"], axis=-1).mean()),
    )


if __name__ == "__main__":
    main()
