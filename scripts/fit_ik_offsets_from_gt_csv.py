#!/usr/bin/env python3
"""Fit GMR IK ``rot_offset`` / ``pos_offset`` from SOMA-Retargeter CSV ground truth.

Recommended: one clean clip, short range, few bodies (avoid fitting everything)::

    python scripts/fit_ik_offsets_from_gt_csv.py \\
      --bvh dataset/selected_sonic/walk_ff_loop_180_R_003__A050.bvh \\
      --csv dataset/selected_sonic_csv/adam_sp/walk_ff_loop_180_R_003__A050.csv \\
      --robot adam_sp --format sonic --src_human bvh_sonic \\
      --bodies foot_bottom_left,foot_bottom_right \\
      --start_frame 10 --end_frame 100 --stride 1 \\
      --set-rot-weight 8 --write

Batch pairing (optional): same basename ``name.bvh`` <-> ``name.csv``.

Method
------
1. Load human frames (loader format) and GT robot ``qpos`` from CSV.
2. FK the GT pose; align robot bodies into the human world via
   ``T_align = T_hips * T_pelvis^{-1}`` so global yaw/root mismatch does not
   pollute local bone-frame offsets.
3. For each IK pair ``(robot_body <- human_bone)``::

       q_rot_offset = q_human^{-1} * q_robot_aligned
       p_pos_offset = R(q_human * q_rot_offset)^{-1} * (p_robot_aligned - p_human)

4. Average over frames/files and optionally write back into the IK JSON
   (both ``ik_match_table1`` and ``ik_match_table2`` when present).

This is a template for other robots: point ``--csv_dir`` / ``--robot`` /
``--format`` / ``--src_human`` at the matching pair.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.params import IK_CONFIG_DICT
from general_motion_retargeting.utils.lafan1 import load_bvh_file
from general_motion_retargeting.utils.soma_csv import load_soma_csv, mean_quat_wxyz


def _robot_joint_names(model: mj.MjModel) -> List[str]:
    """DoF joint names in qpos[7:] order (skip freejoint)."""
    names = []
    for i in range(model.njnt):
        jtype = model.jnt_type[i]
        if jtype == mj.mjtJoint.mjJNT_FREE:
            continue
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i)
        if name is None:
            raise RuntimeError(f"Unnamed joint id={i}")
        names.append(name)
    return names


def _pair_files(bvh_dir: Path, csv_dir: Path) -> List[Tuple[Path, Path]]:
    pairs = []
    for bvh in sorted(bvh_dir.glob("*.bvh")):
        csv_path = csv_dir / f"{bvh.stem}.csv"
        if csv_path.is_file():
            pairs.append((bvh, csv_path))
    return pairs


def _se3_from_pos_quat(pos, quat_wxyz) -> Tuple[np.ndarray, R]:
    return np.asarray(pos, dtype=float), R.from_quat(quat_wxyz, scalar_first=True)


def _apply_align(
    p: np.ndarray, q: R, p_ref: np.ndarray, q_ref: R, p_src: np.ndarray, q_src: R
) -> Tuple[np.ndarray, R]:
    """Map pose from src frame into ref frame: T = T_ref * T_src^{-1} * T."""
    # x_ref = R_ref R_src^{-1} (x - p_src) + p_ref
    R_align = q_ref * q_src.inv()
    p_out = R_align.apply(p - p_src) + p_ref
    q_out = R_align * q
    return p_out, q_out


def _scaled_human_quats_and_pos(
    retargeter: GMR, human_frame: dict
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Human targets after scale + ground, but **identity** rot/pos offsets.

    Temporarily zero offsets so fitted values replace (not compound) old bias.
    """
    saved_pos = {k: v.copy() for k, v in retargeter.pos_offsets1.items()}
    saved_rot = dict(retargeter.rot_offsets1)
    try:
        for k in list(retargeter.pos_offsets1.keys()):
            retargeter.pos_offsets1[k] = np.zeros(3)
            retargeter.rot_offsets1[k] = R.identity()
        retargeter.last_human_data = None
        retargeter.update_targets(human_frame, offset_to_ground=True, no_fly=True)
        out = {}
        for bone, (pos, quat) in retargeter.scaled_human_data.items():
            out[bone] = (np.asarray(pos, float), np.asarray(quat, float))
        return out
    finally:
        retargeter.pos_offsets1 = saved_pos
        retargeter.rot_offsets1 = saved_rot


def fit_offsets_for_pair(
    retargeter: GMR,
    human_frames: list,
    qpos_gt: np.ndarray,
    robot_to_human: Dict[str, str],
    stride: int = 1,
    max_frames: Optional[int] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
) -> Dict[str, dict]:
    """Return {robot_body: {rot_wxyz, pos, n, mean_ang_before_deg}}."""
    model = retargeter.model
    data = mj.MjData(model)
    pelvis = retargeter.robot_root_name
    hips = retargeter.human_root_name

    n = min(len(human_frames), len(qpos_gt))
    start = max(0, int(start_frame))
    end = n if end_frame is None else min(n, int(end_frame))
    if max_frames is not None:
        end = min(end, start + int(max_frames))
    if end <= start:
        raise ValueError(f"Empty frame range: start={start}, end={end}, n={n}")
    indices = list(range(start, end, max(1, stride)))

    acc_quat: Dict[str, List[np.ndarray]] = {rb: [] for rb in robot_to_human}
    acc_pos: Dict[str, List[np.ndarray]] = {rb: [] for rb in robot_to_human}

    for fi in indices:
        human = _scaled_human_quats_and_pos(retargeter, human_frames[fi])
        if hips not in human:
            continue
        data.qpos[:] = qpos_gt[fi]
        mj.mj_forward(model, data)

        p_hips, q_hips = _se3_from_pos_quat(*human[hips])
        p_pel = data.xpos[model.body(pelvis).id].copy()
        q_pel = R.from_quat(data.xquat[model.body(pelvis).id], scalar_first=True)

        for rb, bone in robot_to_human.items():
            if bone not in human:
                continue
            try:
                bid = model.body(rb).id
            except KeyError:
                continue
            p_h, q_h_wxyz = human[bone]
            q_h = R.from_quat(q_h_wxyz, scalar_first=True)
            p_r = data.xpos[bid].copy()
            q_r = R.from_quat(data.xquat[bid], scalar_first=True)
            p_ra, q_ra = _apply_align(p_r, q_r, p_hips, q_hips, p_pel, q_pel)

            # q_h * q_off = q_ra  =>  q_off = q_h^{-1} * q_ra
            q_off = q_h.inv() * q_ra
            q_tgt = q_h * q_off
            p_off = q_tgt.inv().apply(p_ra - p_h)

            acc_quat[rb].append(q_off.as_quat(scalar_first=True))
            acc_pos[rb].append(p_off)

    results = {}
    for rb, bone in robot_to_human.items():
        if not acc_quat[rb]:
            continue
        q_mean = mean_quat_wxyz(np.stack(acc_quat[rb], axis=0))
        p_mean = np.mean(np.stack(acc_pos[rb], axis=0), axis=0)
        # residual angular spread
        qm = R.from_quat(q_mean, scalar_first=True)
        angs = []
        for qi in acc_quat[rb]:
            angs.append(np.degrees((qm.inv() * R.from_quat(qi, scalar_first=True)).magnitude()))
        results[rb] = {
            "human": bone,
            "rot_wxyz": q_mean.tolist(),
            "pos": p_mean.tolist(),
            "n": len(acc_quat[rb]),
            "quat_std_deg": float(np.mean(angs)),
            "pos_norm": float(np.linalg.norm(p_mean)),
        }
    return results


def _update_ik_json(
    cfg: dict,
    fitted: Dict[str, dict],
    fit_pos: bool,
    set_rot_weight: Optional[float],
    only_bodies: Optional[Sequence[str]],
) -> dict:
    cfg = copy.deepcopy(cfg)
    bodies = set(only_bodies) if only_bodies else set(fitted.keys())
    for table_name in ("ik_match_table1", "ik_match_table2"):
        table = cfg.get(table_name)
        if not isinstance(table, dict):
            continue
        for rb, info in fitted.items():
            if rb not in bodies or rb not in table:
                continue
            entry = table[rb]
            # [human, pos_w, rot_w, pos_off, rot_off]
            entry[4] = [float(x) for x in info["rot_wxyz"]]
            if fit_pos:
                entry[3] = [float(x) for x in info["pos"]]
            if set_rot_weight is not None and entry[2] == 0:
                entry[2] = float(set_rot_weight)
    return cfg


def main():
    parser = argparse.ArgumentParser(
        description="Fit GMR IK rot_offset/pos_offset from SOMA GT CSV + source BVH."
    )
    parser.add_argument("--bvh", type=str, default=None, help="Single BVH file")
    parser.add_argument("--csv", type=str, default=None, help="Single GT CSV file")
    parser.add_argument("--bvh_dir", type=str, default=None, help="Directory of BVHs")
    parser.add_argument("--csv_dir", type=str, default=None, help="Directory of GT CSVs")
    parser.add_argument("--robot", type=str, required=True, help="GMR robot name, e.g. adam_sp")
    parser.add_argument(
        "--format",
        type=str,
        default="sonic",
        help="BVH loader format (sonic/lafan1/mocap/...)",
    )
    parser.add_argument(
        "--src_human",
        type=str,
        default=None,
        help="IK_CONFIG_DICT key, default bvh_<format>",
    )
    parser.add_argument(
        "--ik_config",
        type=str,
        default=None,
        help="Override path to IK JSON (default from params.IK_CONFIG_DICT)",
    )
    parser.add_argument(
        "--bodies",
        type=str,
        default=None,
        help="Comma-separated robot body names to fit (default: all in ik_match_table1)",
    )
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth frame (default 1)")
    parser.add_argument("--start_frame", type=int, default=0, help="First frame index (inclusive)")
    parser.add_argument(
        "--end_frame",
        type=int,
        default=None,
        help="End frame index (exclusive). Example: --start_frame 10 --end_frame 100",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Optional cap counted from start_frame",
    )
    parser.add_argument(
        "--fit-pos",
        dest="fit_pos",
        action="store_true",
        default=False,
        help="Also write pos_offset (default: only rot_offset)",
    )
    parser.add_argument(
        "--set-rot-weight",
        type=float,
        default=None,
        help="If a fitted body had rot_weight==0, set it to this value when writing",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write fitted offsets back into the IK JSON (with .bak backup)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write updated JSON (default: in-place with --write)",
    )
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        help="Optional JSON report path for fitted values",
    )
    args = parser.parse_args()

    src_human = args.src_human or f"bvh_{args.format}"
    if args.ik_config:
        ik_path = Path(args.ik_config)
    else:
        if src_human not in IK_CONFIG_DICT or args.robot not in IK_CONFIG_DICT[src_human]:
            raise KeyError(
                f"No IK config for src_human={src_human!r} robot={args.robot!r}. "
                f"Pass --ik_config explicitly."
            )
        ik_path = Path(IK_CONFIG_DICT[src_human][args.robot])

    if args.bvh and args.csv:
        pairs = [(Path(args.bvh), Path(args.csv))]
    elif args.bvh_dir and args.csv_dir:
        pairs = _pair_files(Path(args.bvh_dir), Path(args.csv_dir))
        if not pairs:
            raise FileNotFoundError(
                f"No matching bvh/csv pairs under {args.bvh_dir} and {args.csv_dir}"
            )
    else:
        raise ValueError("Provide either (--bvh and --csv) or (--bvh_dir and --csv_dir)")

    print(f"IK config: {ik_path}")
    print(f"Pairs: {len(pairs)}")

    # Probe height / model from first file
    frames0, height0 = load_bvh_file(str(pairs[0][0]), format=args.format)
    retargeter = GMR(
        src_human=src_human,
        tgt_robot=args.robot,
        actual_human_height=height0,
        verbose=False,
    )
    joint_names = _robot_joint_names(retargeter.model)
    print(f"Robot joints ({len(joint_names)}): {joint_names[:4]} ...")

    table1 = retargeter.ik_match_table1
    robot_to_human = {rb: entry[0] for rb, entry in table1.items()}
    if args.bodies:
        want = [b.strip() for b in args.bodies.split(",") if b.strip()]
        missing = [b for b in want if b not in robot_to_human]
        if missing:
            raise KeyError(f"--bodies not in ik_match_table1: {missing}")
        robot_to_human = {b: robot_to_human[b] for b in want}

    # Accumulate per-frame quats/pos across files (re-run with merged report only
    # keeps per-file means; for merging we weight each file by its sample count).
    weighted_quat: Dict[str, List[np.ndarray]] = {rb: [] for rb in robot_to_human}
    weighted_pos: Dict[str, List[Tuple[np.ndarray, int]]] = {
        rb: [] for rb in robot_to_human
    }
    per_file = {}

    for bvh_path, csv_path in tqdm(pairs, desc="fit"):
        frames, height = load_bvh_file(str(bvh_path), format=args.format)
        if abs(height - height0) > 1e-6:
            retargeter = GMR(
                src_human=src_human,
                tgt_robot=args.robot,
                actual_human_height=height,
                verbose=False,
            )
            height0 = height

        qpos_gt, _used = load_soma_csv(csv_path, joint_names=joint_names)
        if len(frames) != len(qpos_gt):
            print(
                f"  WARN {bvh_path.name}: bvh={len(frames)} csv={len(qpos_gt)}, truncating"
            )
        fitted = fit_offsets_for_pair(
            retargeter,
            frames,
            qpos_gt,
            robot_to_human,
            stride=args.stride,
            max_frames=args.max_frames,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
        )
        per_file[bvh_path.stem] = fitted
        for rb, info in fitted.items():
            w = max(1, int(info["n"]))
            for _ in range(w):
                weighted_quat[rb].append(np.array(info["rot_wxyz"], dtype=float))
            weighted_pos[rb].append((np.array(info["pos"], dtype=float), w))

    merged = {}
    print("\n=== Fitted offsets (aligned to human hips) ===")
    for rb, bone in robot_to_human.items():
        if not weighted_quat[rb]:
            print(f"  {rb:22s} <- {bone:12s}  SKIP (no samples)")
            continue
        q = mean_quat_wxyz(np.stack(weighted_quat[rb], axis=0))
        wsum = sum(w for _, w in weighted_pos[rb])
        p = sum(p_i * w for p_i, w in weighted_pos[rb]) / max(wsum, 1)
        merged[rb] = {
            "human": bone,
            "rot_wxyz": q.tolist(),
            "pos": p.tolist(),
            "n_files": len(per_file),
            "pos_norm": float(np.linalg.norm(p)),
        }
        print(
            f"  {rb:22s} <- {bone:12s}  "
            f"rot={np.array(q).round(4).tolist()}  "
            f"pos={p.round(4).tolist()}  (|pos|={np.linalg.norm(p):.4f})"
        )

    report = {"ik_config": str(ik_path), "merged": merged, "per_file": per_file}
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote report: {args.report}")

    if args.write or args.output:
        with ik_path.open() as f:
            cfg = json.load(f)
        new_cfg = _update_ik_json(
            cfg,
            merged,
            fit_pos=args.fit_pos,
            set_rot_weight=args.set_rot_weight,
            only_bodies=list(robot_to_human.keys()),
        )
        out_path = Path(args.output) if args.output else ik_path
        if args.write and out_path.resolve() == ik_path.resolve():
            bak = ik_path.with_suffix(ik_path.suffix + ".bak")
            shutil.copy2(ik_path, bak)
            print(f"Backup: {bak}")
        out_path.write_text(json.dumps(new_cfg, indent=4) + "\n")
        print(f"Wrote IK config: {out_path}")
    else:
        print("\nDry-run only. Pass --write to update the IK JSON.")


if __name__ == "__main__":
    main()
