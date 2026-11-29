"""Read-only CR5 port 30004 gravity check. Run with --help."""
import argparse
import json
import socket
from datetime import datetime
from pathlib import Path

import numpy as np

from sdk.dobot_api import MyType


def read_frame(sock):
    data = bytearray()
    while len(data) < MyType.itemsize:
        chunk = sock.recv(MyType.itemsize - len(data))
        if not chunk:
            raise ConnectionError("反馈连接提前关闭")
        data.extend(chunk)
    frame = np.frombuffer(data, dtype=MyType)[0]
    if frame["len"] != MyType.itemsize or frame["TestValue"] != 0x0123456789ABCDEF:
        raise ValueError("反馈帧长度或校验标记不匹配，请核对 CR5 固件和 SDK")
    return frame


FIELDS = ("ActualTCPForce", "SixForceValue", "ToolVectorActual")


def capture(ip, samples):
    rows = []
    # Connect after the operator confirms settling, so old poses aren't buffered.
    with socket.create_connection((ip, 30004), timeout=5) as sock:
        for _ in range(samples):
            frame = read_frame(sock)
            row = {name: frame[name].tolist() for name in FIELDS}
            if not np.isfinite(list(row.values())).all():
                raise ValueError("反馈包含无效数值")
            for name in ("TimeStamp", "User", "Tool", "SixForceOnline"):
                row[name] = int(frame[name])
            row["Load"] = float(frame["Load"])
            if not row["SixForceOnline"]:
                raise ValueError("SixForceOnline 为 0，请确认六维力传感器在线")
            if row["User"] != 0 or row["Tool"] != 0:
                raise ValueError("本测试按用户 0、工具 0 计算，请确认两者均为 0")
            rows.append(row)
    return rows


def analyze(groups, mass):
    if len(groups) < 3:
        print("至少需要三个不同朝向的静止姿态，当前数据仅供查看。")
        return
    weight = mass * 9.81
    gravity_dirs = []
    for rows in groups:
        angles = np.deg2rad([r["ToolVectorActual"][3:] for r in rows])
        roll, pitch = angles[:, 0], angles[:, 1]
        # Rz(yaw) Ry(pitch) Rx(roll), base gravity points toward -Z.
        directions = np.column_stack((np.sin(pitch), -np.sin(roll)*np.cos(pitch),
                                      -np.cos(roll)*np.cos(pitch)))
        gravity_dirs.append(directions.mean(axis=0))
    dirs = np.array(gravity_dirs)
    centered = dirs - dirs.mean(axis=0)
    spread = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    if spread < 0.25:
        print("工具系重力方向变化不足，请增加明显不同的倾角后再比较。")
        return
    print(f"已知重量 {weight:.2f} N。下列模型假设力按工具 0 轴表达，含固定零偏。")
    for field in FIELDS[:2]:
        forces = [np.array([r[field][:3] for r in group]) for group in groups]
        means = np.array([f.mean(axis=0) for f in forces])
        delta = means - means.mean(axis=0)
        slope = np.sum(delta * centered) / np.sum(centered**2)
        residual = np.sqrt(np.mean(np.sum((delta - slope*centered)**2, axis=1)))
        noise = max(np.sqrt(np.mean(np.sum((f-f.mean(axis=0))**2, axis=1))) for f in forces)
        print(f"{field}: 工具系重力拟合 {slope:.2f} N（已知重量的 {slope/weight:+.1%}），"
              f"姿态间拟合残差 {residual:.2f}，最大姿态内波动 {noise:.2f}，"
              f"平均力向量 {means.mean(axis=0).round(2)}（按输入为 N 解释）")
    print("幅值接近 100% 且残差、波动相对重量较小，支持保留完整工具系重力；"
          "负号表示反向约定。接近 0% 只说明未检出该模式：还要排除基座系表达、"
          "通道无响应及单位差异。固定偏置与基座系恒定重力不能仅靠转腕分开。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-ip", default="192.168.5.5")
    parser.add_argument("--mass-kg", required=True, type=float, help="传感器外侧已知总质量 kg")
    parser.add_argument("--samples", type=int, default=50, help="每次回车后连续记录的帧数")
    parser.add_argument("--output", type=Path, help="新建 JSONL 文件")
    args = parser.parse_args()
    if not np.isfinite(args.mass_kg) or args.mass_kg <= 0 or args.samples < 2:
        parser.error("质量必须为正且有限，每个姿态至少两帧")
    output = args.output or Path(datetime.now().strftime("cr5_gravity_%Y%m%d_%H%M%S_%f.jsonl"))
    groups = []
    with output.open("x", encoding="utf-8") as log:
        print(f"记录到 {output.resolve()}。保持基座 Z 向上、用户/工具为 0、导纳关闭、"
              "负载配置及清零状态固定。每次悬空停稳、松手后回车；q 结束。")
        while True:
            try:
                answer = input(f"姿态 {len(groups)+1} [回车/q]：").strip().lower()
            except (KeyboardInterrupt, EOFError):
                break
            if answer == "q":
                break
            if answer:
                continue
            rows = capture(args.robot_ip, args.samples)
            groups.append(rows)
            for row in rows:
                log.write(json.dumps(dict(pose=len(groups), mass_kg=args.mass_kg, **row)) + "\n")
            log.flush()
            print(f"已保存 {len(rows)} 帧")
    analyze(groups, args.mass_kg)


if __name__ == "__main__":
    main()
