#!/usr/bin/env python3
"""Load / inspect a multimodal motion npz and sanity-check fields.

Example::

    python scripts/demo_multimodal_npz.py \\
      dataset/selected_sonic_multimodal/adam_sp/walk_ff_loop_180_R_003__A050.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from general_motion_retargeting.motion_retarget import qvel_from_qpos_central


REQUIRED = [
    "fps",
    "num_frames",
    "human_joint_names",
    "human_joint_pos",
    "human_joint_quat",
    "human_root_lin_vel",
    "human_root_ang_vel",
    "robot_root_pos",
    "robot_root_quat",
    "robot_dof_pos",
    "robot_dof_names",
    "robot_root_lin_vel",
    "robot_root_ang_vel",
    "robot_dof_vel",
]


def _scalar(x):
    a = np.asarray(x)
    return a.reshape(-1)[0].item() if a.size else None


def _as_dict(npz_path: Path) -> dict:
    raw = np.load(npz_path, allow_pickle=True)
    return {k: raw[k] for k in raw.files}


def _check_shapes(d: dict, errors: list[str], warns: list[str]) -> int:
    T = int(_scalar(d["num_frames"]))
    fps = int(_scalar(d["fps"]))
    n_human = len(d["human_joint_names"])
    n_dof = len(d["robot_dof_names"])

    expect = {
        "human_joint_pos": (T, n_human, 3),
        "human_joint_quat": (T, n_human, 4),
        "human_root_lin_vel": (T, 3),
        "human_root_ang_vel": (T, 3),
        "robot_root_pos": (T, 3),
        "robot_root_quat": (T, 4),
        "robot_dof_pos": (T, n_dof),
        "robot_root_lin_vel": (T, 3),
        "robot_root_ang_vel": (T, 3),
        "robot_dof_vel": (T, n_dof),
    }
    for k, shp in expect.items():
        got = tuple(d[k].shape)
        if got != shp:
            errors.append(f"{k}: shape {got} != {shp}")

    if fps <= 0:
        errors.append(f"fps={fps} invalid")
    if T <= 1:
        warns.append(f"num_frames={T} too short for velocity check")
    return T


def _check_quat(name: str, quat: np.ndarray, errors: list[str], warns: list[str]):
    n = np.linalg.norm(quat.reshape(-1, 4), axis=-1)
    if not np.isfinite(n).all():
        errors.append(f"{name}: non-finite quaternion")
        return
    bad = np.abs(n - 1.0)
    if bad.max() > 1e-2:
        errors.append(f"{name}: ||q|| max err {bad.max():.3e}")
    elif bad.max() > 1e-4:
        warns.append(f"{name}: ||q|| max err {bad.max():.3e}")


def _check_vel_vs_fd(d: dict, errors: list[str], warns: list[str], atol: float = 1e-4):
    """Recompute robot qvel from pose and compare packed velocities."""
    fps = float(_scalar(d["fps"]))
    qpos = np.concatenate(
        [d["robot_root_pos"], d["robot_root_quat"], d["robot_dof_pos"]], axis=-1
    )
    qvel_ref = np.asarray(qvel_from_qpos_central(qpos, fps), dtype=np.float64)
    packed = np.concatenate(
        [d["robot_root_lin_vel"], d["robot_root_ang_vel"], d["robot_dof_vel"]],
        axis=-1,
    )
    if packed.shape != qvel_ref.shape:
        errors.append(
            f"robot vel shape {packed.shape} != recomputed {qvel_ref.shape}"
        )
        return
    diff = np.abs(packed - qvel_ref)
    max_err = float(diff.max())
    mean_err = float(diff.mean())
    if max_err > atol:
        errors.append(
            f"robot vel vs central-diff mismatch: max={max_err:.3e} mean={mean_err:.3e}"
        )
    else:
        warns.append(  # reuse as info channel below
            f"[ok] robot vel matches central-diff (max_err={max_err:.3e})"
        )


def _check_vs_source_robot(d: dict, errors: list[str], warns: list[str]):
    src = str(_scalar(d.get("source_robot_npz", "")))
    if not src:
        warns.append("no source_robot_npz recorded")
        return
    p = Path(src)
    if not p.is_file():
        # try relative to repo
        p = _REPO / src
    if not p.is_file():
        warns.append(f"source robot npz missing: {src}")
        return
    r = np.load(p, allow_pickle=True)
    pairs = [
        ("robot_root_pos", "root_pos"),
        ("robot_root_quat", "root_rot"),
        ("robot_dof_pos", "dof_pos"),
    ]
    T = int(_scalar(d["num_frames"]))
    for mk, rk in pairs:
        a = np.asarray(d[mk][:T], dtype=np.float64)
        b = np.asarray(r[rk][:T], dtype=np.float64)
        if a.shape != b.shape:
            errors.append(f"{mk} vs source {rk}: shape {a.shape} != {b.shape}")
            continue
        # quat hemisphere
        if "quat" in mk or "rot" in rk:
            # compare rotations, not raw quat signs
            ra = R.from_quat(a, scalar_first=True)
            rb = R.from_quat(b, scalar_first=True)
            err = (ra.inv() * rb).magnitude().max()
            if err > 1e-5:
                errors.append(f"{mk} vs source {rk}: max rot err {err:.3e} rad")
        else:
            err = float(np.abs(a - b).max())
            if err > 1e-5:
                errors.append(f"{mk} vs source {rk}: max abs err {err:.3e}")


def demo(npz_path: Path, dump_dir: Path | None = None) -> int:
    print(f"=== multimodal demo: {npz_path} ===")
    d = _as_dict(npz_path)

    print("\n[keys as dict]")
    for k in sorted(d.keys()):
        a = d[k]
        if a.ndim == 0 or a.size <= 4:
            print(f"  {k:28s} = {a}")
        else:
            print(f"  {k:28s} shape={a.shape} dtype={a.dtype}")

    missing = [k for k in REQUIRED if k not in d]
    errors: list[str] = []
    infos: list[str] = []
    if missing:
        errors.append(f"missing keys: {missing}")
        print("\nFAIL:", errors[0])
        return 1

    T = _check_shapes(d, errors, infos)
    _check_quat("robot_root_quat", d["robot_root_quat"], errors, infos)
    _check_quat("human_joint_quat", d["human_joint_quat"], errors, infos)
    _check_vel_vs_fd(d, errors, infos)
    _check_vs_source_robot(d, errors, infos)

    # finite / magnitude sanity
    for k in (
        "robot_root_lin_vel",
        "robot_root_ang_vel",
        "robot_dof_vel",
        "human_root_lin_vel",
        "human_root_ang_vel",
    ):
        a = d[k]
        if not np.isfinite(a).all():
            errors.append(f"{k}: non-finite values")
        elif float(np.abs(a).max()) == 0.0:
            errors.append(f"{k}: all zeros (unexpected)")
        else:
            mean_n = float(np.linalg.norm(a.reshape(T, -1), axis=-1).mean())
            infos.append(f"[ok] {k}: mean||·||={mean_n:.4f} max|·|={float(np.abs(a).max()):.4f}")

    print("\n[sample frame 0]")
    print("  robot_root_pos ", d["robot_root_pos"][0])
    print("  robot_root_quat", d["robot_root_quat"][0])
    print("  robot_dof_pos[:5]", d["robot_dof_pos"][0, :5])
    print("  robot_root_lin_vel", d["robot_root_lin_vel"][0])
    print("  robot_root_ang_vel", d["robot_root_ang_vel"][0])
    print("  robot_dof_vel[:5]", d["robot_dof_vel"][0, :5])
    hips = 0
    names = list(d["human_joint_names"])
    if "Hips" in names:
        hips = names.index("Hips")
    print("  human Hips pos ", d["human_joint_pos"][0, hips])
    print("  human_root_lin_vel", d["human_root_lin_vel"][0])

    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
        # "decompress" to plain .npy files for inspection
        for k, v in d.items():
            np.save(dump_dir / f"{k}.npy", v)
        # also a tiny readable summary
        summary = {
            "fps": int(_scalar(d["fps"])),
            "num_frames": int(_scalar(d["num_frames"])),
            "robot": str(_scalar(d["robot"])),
            "human_format": str(_scalar(d["human_format"])),
            "n_human_joints": len(d["human_joint_names"]),
            "n_robot_dofs": len(d["robot_dof_names"]),
            "human_joint_names": names,
            "robot_dof_names": list(d["robot_dof_names"]),
            "ik_map": list(
                zip(
                    [str(x) for x in d["ik_human_names"]],
                    [str(x) for x in d["ik_robot_body_names"]],
                )
            ),
        }
        import json

        (dump_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n[decompressed] -> {dump_dir}/ (*.npy + summary.json)")

    print("\n[checks]")
    for msg in infos:
        print(" ", msg)
    if errors:
        print("\nFAIL:")
        for e in errors:
            print(" ", e)
        return 1
    print("\nPASS: multimodal npz looks consistent.")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "npz",
        nargs="?",
        default="dataset/selected_sonic_multimodal/adam_sp/walk_ff_loop_180_R_003__A050.npz",
    )
    p.add_argument(
        "--dump_dir",
        type=str,
        default="",
        help="If set, decompress all arrays to this folder as .npy + summary.json",
    )
    args = p.parse_args()
    dump = Path(args.dump_dir) if args.dump_dir else Path("out/multimodal_demo_walk")
    # always dump for the demo request
    raise SystemExit(demo(Path(args.npz), dump_dir=dump))


if __name__ == "__main__":
    main()
