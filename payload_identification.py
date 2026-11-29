"""Static gripper identification for the project's Dobot CR5 dashboard SDK."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time

import numpy as np


@dataclass
class GripperPayload:
    mass_kg: float
    center_of_mass_m: np.ndarray
    bias_wrench: np.ndarray
    force_rms_n: float
    torque_rms_nm: float
    gravity_base: tuple = (0.0, 0.0, -9.81)
    wrench_sign: int = 1
    mass_is_constrained: bool = False

    def correct_wrench(self, raw_tool0_wrench):
        """Apply the fitted bias to a fresh GetForce(0) vector; gravity remains."""
        raw = np.asarray(raw_tool0_wrench, dtype=float)
        if raw.shape != (6,) or not np.isfinite(raw).all():
            raise ValueError("Expected six finite GetForce(0) components")
        return self.wrench_sign * raw - self.bias_wrench

    def export(self, path):
        """Write gravity in base axes and the center of mass in tool 0 axes."""
        gravity_force = self.mass_kg * np.asarray(self.gravity_base)
        result = {
            "gravity_force_base_N": gravity_force.tolist(),
            "weight_N": float(np.linalg.norm(gravity_force)),
            "center_of_mass_tool0_m": self.center_of_mass_m.tolist(),
            "mass_is_constrained": self.mass_is_constrained,
        }
        Path(path).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                              encoding="utf-8")


def _vector_reply(reply):
    match = re.match(r"^\s*0\s*,\s*\{([^{}]*)\}", str(reply))
    if not match:
        raise RuntimeError(f"CR5 command failed: {reply!r}")
    values = np.array([float(x) for x in match[1].split(",")])
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid CR5 six-axis reply: {reply!r}")
    return values


def identify_gripper_payload(dashboard, poses, move_and_wait, *,
                             gravity_base=(0., 0., -9.81), wrench_sign=1,
                             samples=12, interval_s=0.03,
                             known_mass_kg=None):
    """Visit taught poses and return mass and CoM relative to tool 0.

    move_and_wait(pose) must return only after reaching the pose and settling.
    GetForce(0) must contain gravity at tool 0, in N and Nm. Set wrench_sign
    to -1 for reaction-wrench convention. No sensor zeroing or payload writes.
    """
    poses = list(poses)
    gravity = np.asarray(gravity_base, dtype=float)
    if len(poses) < 3 or samples < 2 or interval_s < 0 or wrench_sign not in (-1, 1):
        raise ValueError("Need >=3 poses, >=2 samples, nonnegative interval and sign +/-1")
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or np.linalg.norm(gravity) == 0:
        raise ValueError("Invalid base-frame gravity vector")

    if known_mass_kg is not None:
        known_mass_kg = float(known_mass_kg)
        if not np.isfinite(known_mass_kg) or known_mass_kg <= 0.0:
            raise ValueError("Known payload mass must be positive")

    force_blocks, torque_blocks, gravity_vectors, measured = [], [], [], []
    for pose in poses:
        move_and_wait(pose)
        for i in range(samples):
            if i:
                time.sleep(interval_s)
            actual = _vector_reply(dashboard.GetPose(user=0, tool=0))
            angles = np.deg2rad(actual[3:])
            sx, sy, sz = np.sin(angles)
            cx, cy, cz = np.cos(angles)
            # CR5 roll/pitch/yaw: base_R_tool = Rz @ Ry @ Rx.
            rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            g = (rz @ ry @ rx).T @ gravity
            x, y, z = g
            cross_g = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            force_blocks.append(np.column_stack((g, np.eye(3))))
            torque_blocks.append(np.column_stack((-cross_g, np.eye(3))))
            gravity_vectors.append(g)
            measured.append(wrench_sign * _vector_reply(dashboard.GetForce(0)))

    wrench = np.asarray(measured)

    def fit(blocks, observations):
        matrix = np.vstack(blocks)
        scales = np.linalg.norm(matrix, axis=0)
        if np.any(scales == 0) or np.linalg.cond(matrix / scales) > 100:
            raise ValueError("Gravity directions too similar: teach more varied wrist tilts")
        target = observations.ravel()
        params = np.linalg.lstsq(matrix, target, rcond=None)[0]
        rms = np.sqrt(np.mean((matrix @ params - target) ** 2))
        return params, float(rms)

    torque, torque_rms = fit(torque_blocks, wrench[:, 3:])
    if known_mass_kg is None:
        force, force_rms = fit(force_blocks, wrench[:, :3])
        mass = float(force[0])
        force_bias = force[1:]
        mass_is_constrained = False
    else:
        mass = known_mass_kg
        force_bias = np.mean(
            wrench[:, :3] - mass * np.asarray(gravity_vectors),
            axis=0,
        )
        force_residual = (
            wrench[:, :3]
            - mass * np.asarray(gravity_vectors)
            - force_bias
        )
        force_rms = float(np.sqrt(np.mean(force_residual**2)))
        mass_is_constrained = True
    if mass <= 0 or mass * np.linalg.norm(gravity) <= force_rms:
        raise ValueError("Load not resolved: check force sign, compensation and readings")
    return GripperPayload(
        mass,
        torque[:3] / mass,
        np.r_[force_bias, torque[3:]],
        force_rms,
        torque_rms,
        tuple(gravity),
        wrench_sign,
        mass_is_constrained,
    )
