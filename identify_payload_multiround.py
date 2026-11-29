"""Repeat CR5 payload identification across multiple wrist pose rounds."""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from payload_identification import identify_gripper_payload


def nearest_rpy(rotation, reference_deg):
    canonical = rotation.as_euler("xyz", degrees=True)
    alternate = np.array(
        [canonical[0] + 180.0, 180.0 - canonical[1], canonical[2] + 180.0]
    )
    reference = np.asarray(reference_deg, dtype=float)
    candidates = []
    for candidate in (canonical, alternate):
        candidate = candidate + 360.0 * np.round(
            (reference - candidate) / 360.0
        )
        error = (candidate - reference + 180.0) % 360.0 - 180.0
        candidates.append((float(np.max(np.abs(error))), candidate))
    return min(candidates, key=lambda item: item[0])[1]


def build_pose_set(original_pose, angle_deg):
    original = np.asarray(original_pose, dtype=float)
    if original.shape != (6,) or not np.all(np.isfinite(original)):
        raise ValueError("original pose must contain six finite values")
    base_rotation = R.from_euler("xyz", original[3:], degrees=True)
    offsets = [
        ("current", np.eye(3)),
        ("local_x_neg", R.from_euler("x", -angle_deg, degrees=True).as_matrix()),
        ("local_x_pos", R.from_euler("x", angle_deg, degrees=True).as_matrix()),
        ("local_y_neg", R.from_euler("y", -angle_deg, degrees=True).as_matrix()),
        ("local_y_pos", R.from_euler("y", angle_deg, degrees=True).as_matrix()),
    ]
    poses = []
    for name, offset in offsets:
        rotation = base_rotation * R.from_matrix(offset)
        poses.append(
            (
                name,
                np.r_[
                    original[:3],
                    nearest_rpy(rotation, original[3:]),
                ],
            )
        )
    return poses


def summarize_results(results):
    masses = np.array([result.mass_kg for result in results], dtype=float)
    coms = np.array([result.center_of_mass_m for result in results], dtype=float)
    biases = np.array([result.bias_wrench for result in results], dtype=float)
    force_rms = np.array([result.force_rms_n for result in results], dtype=float)
    torque_rms = np.array([result.torque_rms_nm for result in results], dtype=float)
    ddof = 1 if len(results) > 1 else 0
    return {
        "rounds": len(results),
        "mass_kg_mean": float(masses.mean()),
        "mass_kg_std": float(masses.std(ddof=ddof)),
        "center_of_mass_m_mean": coms.mean(axis=0).tolist(),
        "center_of_mass_m_std": coms.std(axis=0, ddof=ddof).tolist(),
        "bias_wrench_mean": biases.mean(axis=0).tolist(),
        "bias_wrench_std": biases.std(axis=0, ddof=ddof).tolist(),
        "force_rms_n_mean": float(force_rms.mean()),
        "torque_rms_nm_mean": float(torque_rms.mean()),
    }


def load_sdk(path):
    spec = importlib.util.spec_from_file_location("dobot_payload_repeat", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_move_and_wait(dashboard, feedback, speed_percent, acceleration_percent):
    def move_and_wait(target):
        response = dashboard.MovJ(
            *[float(value) for value in target],
            0,
            user=0,
            tool=0,
            a=acceleration_percent,
            v=speed_percent,
        )
        if not str(response).startswith("0,"):
            raise RuntimeError(f"MovJ rejected: {response}")
        deadline = time.monotonic() + 20.0
        moving = False
        while time.monotonic() < deadline:
            packet = feedback.feedBackData()
            if packet is None:
                time.sleep(0.02)
                continue
            mode = int(packet["RobotMode"][0])
            collision = int(packet["CollisionState"][0])
            if collision or mode == 11:
                dashboard.Stop()
                raise RuntimeError(f"Collision during pose move: mode={mode}")
            if mode == 9:
                dashboard.Stop()
                raise RuntimeError("Robot error during pose move")
            if mode == 7:
                moving = True
            if moving and mode == 5:
                time.sleep(0.5)
                return
            time.sleep(0.05)
        dashboard.Stop()
        raise RuntimeError(f"MoveJ timeout: {np.asarray(target).tolist()}")

    return move_and_wait


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-ip", default="192.168.5.5")
    parser.add_argument(
        "--sdk",
        type=Path,
        default=Path(__file__).with_name("sdk") / "dobot_api.py",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--angle-deg", type=float, default=20.0)
    parser.add_argument("--known-mass-kg", type=float)
    parser.add_argument("--wrench-sign", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--speed-percent", type=int, default=5)
    parser.add_argument("--acceleration-percent", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="perform pose moves and identification",
    )
    args = parser.parse_args()
    if args.rounds < 1 or args.samples < 2:
        parser.error("--rounds must be >=1 and --samples >=2")
    if not 0.0 < args.angle_deg < 90.0:
        parser.error("--angle-deg must be in (0, 90)")
    if args.known_mass_kg is not None and args.known_mass_kg <= 0.0:
        parser.error("--known-mass-kg must be positive")
    if not 1 <= args.speed_percent <= 100:
        parser.error("--speed-percent must be in [1, 100]")
    if not 1 <= args.acceleration_percent <= 100:
        parser.error("--acceleration-percent must be in [1, 100]")
    if not args.sdk.is_file():
        parser.error(f"Dobot SDK not found: {args.sdk}")

    sdk = load_sdk(args.sdk)
    dashboard = sdk.DobotApiDashboard(args.robot_ip, 29999)
    feedback = sdk.DobotApiFeedBack(args.robot_ip, 30004)
    output = args.output or Path(
        datetime.now().strftime("logs/payload_multiround_%Y%m%d_%H%M%S.json")
    )
    original_pose = None
    try:
        packet = feedback.feedBackData()
        if packet is None:
            raise RuntimeError("CR5 feedback is unavailable")
        mode = int(packet["RobotMode"][0])
        if int(packet["CollisionState"][0]) != 0 or mode in (9, 11):
            raise RuntimeError("clear robot errors/collisions first")
        if int(packet["EnableStatus"][0]) != 1:
            response = dashboard.EnableRobot()
            if not str(response).startswith("0,"):
                raise RuntimeError(f"EnableRobot failed: {response}")
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                packet = feedback.feedBackData()
                if packet is not None and int(packet["EnableStatus"][0]) == 1:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("CR5 did not become enabled")
        original_pose = np.asarray(packet["ToolVectorActual"][0], dtype=float)
        poses = build_pose_set(original_pose, args.angle_deg)
        print(
            f"poses={[name for name, _ in poses]} "
            f"rounds={args.rounds} samples={args.samples}",
            flush=True,
        )
        if not args.execute:
            for name, pose in poses:
                print(name, pose.tolist())
            return

        move_and_wait = make_move_and_wait(
            dashboard,
            feedback,
            args.speed_percent,
            args.acceleration_percent,
        )
        round_results = []
        for round_index in range(args.rounds):
            ordered_poses = list(poses)
            np.random.RandomState(1000 + round_index).shuffle(ordered_poses)
            result = identify_gripper_payload(
                dashboard,
                [pose for _, pose in ordered_poses],
                move_and_wait,
                wrench_sign=args.wrench_sign,
                samples=args.samples,
                interval_s=0.03,
                known_mass_kg=args.known_mass_kg,
            )
            round_results.append(result)
            print(
                f"round {round_index + 1}: "
                f"mass={result.mass_kg:.9f} kg "
                f"com={np.round(result.center_of_mass_m, 6).tolist()} "
                f"force_rms={result.force_rms_n:.6f} N",
                flush=True,
            )
        summary = summarize_results(round_results)
        summary["known_mass_kg"] = args.known_mass_kg
        summary["angle_deg"] = args.angle_deg
        summary["wrench_sign"] = args.wrench_sign
        summary["pose_names"] = [name for name, _ in poses]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2), flush=True)
        print(f"saved {output.resolve()}", flush=True)
    finally:
        if original_pose is not None and args.execute:
            try:
                make_move_and_wait(
                    dashboard,
                    feedback,
                    args.speed_percent,
                    args.acceleration_percent,
                )(original_pose)
                print("restored original pose", flush=True)
            except Exception:
                try:
                    dashboard.Stop()
                except Exception:
                    pass
        try:
            feedback.socket_dobot.close()
        except Exception:
            pass
        try:
            dashboard.socket_dobot.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
