"""Load SOMA-Retargeter-style robot CSV into MuJoCo qpos (meters, wxyz, radians).

CSV layout (see soma_retargeter/assets/csv.py)::

    Frame,
    root_translateX/Y/Z_cm,
    root_rotateX/Y/Z_deg,   # scipy Euler 'xyz'
    joint0_deg, joint1_deg, ...

Joint column names should match the robot MJCF / GMR DoF order when
``dof_permutation`` is None (adam_sp matches).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R


def load_soma_csv(
    csv_path: str | Path,
    joint_names: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Load one SOMA CSV into qpos of shape (T, 7 + njoint).

    Parameters
    ----------
    csv_path :
        Path to ``*.csv``.
    joint_names :
        Expected joint column order (GMR / MJCF order). If given, CSV columns
        are reordered to match. If None, use CSV order after the 6 root fields.

    Returns
    -------
    qpos : (T, 7+n) float64
        ``[root_pos_m(3), root_quat_wxyz(4), joints_rad(n)]``.
    used_joint_names : list[str]
        Joint names in ``qpos[:, 7:]`` column order.
    """
    csv_path = Path(csv_path)
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {csv_path}")
        fields = list(reader.fieldnames)
        rows = list(reader)

    required_root = [
        "root_translateX",
        "root_translateY",
        "root_translateZ",
        "root_rotateX",
        "root_rotateY",
        "root_rotateZ",
    ]
    for k in required_root:
        if k not in fields:
            raise KeyError(f"{csv_path}: missing column '{k}'")

    csv_joint_cols = [c for c in fields if c not in ("Frame", *required_root)]
    if not csv_joint_cols:
        raise ValueError(f"{csv_path}: no joint columns found")

    if joint_names is None:
        ordered = csv_joint_cols
    else:
        missing = [n for n in joint_names if n not in csv_joint_cols]
        if missing:
            raise KeyError(
                f"{csv_path}: CSV missing joints required by robot model: {missing}"
            )
        extra = [n for n in csv_joint_cols if n not in joint_names]
        if extra:
            # Allow extras (ignore); require all model joints present.
            pass
        ordered = list(joint_names)

    T = len(rows)
    n = len(ordered)
    qpos = np.zeros((T, 7 + n), dtype=np.float64)
    for i, row in enumerate(rows):
        pos_cm = np.array(
            [float(row["root_translateX"]), float(row["root_translateY"]), float(row["root_translateZ"])],
            dtype=np.float64,
        )
        euler_deg = np.array(
            [float(row["root_rotateX"]), float(row["root_rotateY"]), float(row["root_rotateZ"])],
            dtype=np.float64,
        )
        # Match SOMA: wp.quat_rpy + scipy as_euler('xyz') round-trip.
        quat_xyzw = R.from_euler("xyz", np.deg2rad(euler_deg)).as_quat()
        quat_wxyz = np.array(
            [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64
        )
        joints_deg = np.array([float(row[name]) for name in ordered], dtype=np.float64)
        qpos[i, 0:3] = pos_cm * 0.01
        qpos[i, 3:7] = quat_wxyz
        qpos[i, 7:] = np.deg2rad(joints_deg)

    return qpos, ordered


def mean_quat_wxyz(quats: np.ndarray) -> np.ndarray:
    """Chordal L2 mean of wxyz quats; sign-aligned to the first sample."""
    q = np.asarray(quats, dtype=np.float64).reshape(-1, 4)
    if len(q) == 0:
        raise ValueError("empty quat list")
    ref = q[0].copy()
    if ref[0] < 0:
        ref = -ref
    aligned = []
    for qi in q:
        if np.dot(qi, ref) < 0:
            qi = -qi
        aligned.append(qi)
    M = np.zeros((4, 4))
    for qi in aligned:
        M += np.outer(qi, qi)
    w, v = np.linalg.eigh(M)
    out = v[:, -1]
    if out[0] < 0:
        out = -out
    return out / np.linalg.norm(out)
