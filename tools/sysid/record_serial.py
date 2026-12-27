#!/usr/bin/env python3
"""接收 Sysid_log 或 RL JustFloat 观测帧并保存 CSV。"""

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import struct
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.sysid.targets import LEG_CHANNELS, SINGLE_MOTOR_FIELDS, TARGET_CHANNELS, WHEEL_CHANNELS

PAYLOAD = struct.Struct("<I6f")
DEFAULT_DATA_LEN = PAYLOAD.size
DEFAULT_PORT = "/dev/ttyUSB0"
DEFAULT_BAUD = 921600
SAMPLE_RATE_HZ = 500
RL_SAMPLE_RATE_HZ = 100
SINGLE_MOTOR_SAMPLE_RATE_HZ = 1000
SERIAL_TARGET_CHANNELS = TARGET_CHANNELS | {"motor": ("motor",)}
SINGLE_MOTOR_DATA_LEN = struct.calcsize("<I4f")


def payload_for_length(data_len):
    # 数据布局为 uint32 时间戳和 float32 数组，时间单位随采集对象而定。
    if not isinstance(data_len, int) or not 4 <= data_len <= 255 or data_len % 4:
        raise ValueError("data_len 必须是 4～252 之间的 4 的倍数（uint32 + float32 数组）")
    return struct.Struct(f"<I{data_len // 4 - 1}f")


def capture_data_len(data_len, *, single_motor):
    if data_len is None:
        return SINGLE_MOTOR_DATA_LEN if single_motor else DEFAULT_DATA_LEN
    if single_motor and data_len != SINGLE_MOTOR_DATA_LEN:
        raise ValueError(f"单电机 Sysid_log 的数据长度必须为 {SINGLE_MOTOR_DATA_LEN} 字节")
    return payload_for_length(data_len).size


def crc16_firmware(data):
    """匹配 soft_crc.c：0x1021 反射为 0x8408，初值 0xFFFF，无最终异或。"""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x8408 if crc & 1 else 0)
    return crc


class FrameDecoder:
    """Incremental decoder for the SysID wire protocol."""

    def __init__(self, on_frame, data_len=DEFAULT_DATA_LEN):
        self.on_frame = on_frame
        self.payload = payload_for_length(data_len)
        self.frame_size = data_len + 5
        self.header = b"s" + bytes([data_len])
        self.pending = bytearray()
        self.rows = 0
        self.crc_errors = 0
        self.trailer_errors = 0
        self.invalid_values = 0
        self.discarded_bytes = 0
        self.timestamp_backtracks = 0
        self.previous_timestamp = None

    def accept(self, chunk):
        self.pending.extend(chunk)
        while True:
            start = self.pending.find(self.header)
            if start < 0:
                # 保留可能被拆开的前缀首字节。
                keep = 1 if self.pending.endswith(self.header[:1]) else 0
                discard = len(self.pending) - keep
                self.discarded_bytes += discard
                del self.pending[:discard]
                return
            if start:
                self.discarded_bytes += start
                del self.pending[:start]
            if len(self.pending) < self.frame_size:
                return
            frame = self.pending[:self.frame_size]
            if frame[-1] != ord("e"):
                self.trailer_errors += 1
                self.discarded_bytes += 1
                del self.pending[:1]
                continue
            expected = int.from_bytes(frame[-3:-1], "little")
            # 对应固件 txbuf + 1，长度 data_len + 1；不包含 txbuf[0]。
            if crc16_firmware(frame[1:-3]) != expected:
                self.crc_errors += 1
                self.discarded_bytes += 1
                del self.pending[:1]
                continue
            timestamp, *values = self.payload.unpack(frame[2:-3])
            del self.pending[:self.frame_size]
            if self.previous_timestamp is not None:
                delta = (timestamp - self.previous_timestamp) & 0xFFFFFFFF
                # 容忍重复、抖动和缺帧；模运算允许正常 uint32 回绕。
                if delta > 0x7FFFFFFF:
                    self.timestamp_backtracks += 1
            self.previous_timestamp = timestamp
            if not all(math.isfinite(value) for value in values):
                self.invalid_values += 1
                continue
            self.on_frame(timestamp, values)
            self.rows += 1

    def status(self, verb="接收"):
        return (f"{verb} {self.rows} 帧，CRC 错误 {self.crc_errors}，"
                f"帧尾错误 {self.trailer_errors}，"
                f"非法数值 {self.invalid_values}，丢弃 {self.discarded_bytes} 字节，"
                f"时间回退 {self.timestamp_backtracks}")


class CsvRecorder(FrameDecoder):
    def __init__(self, output, data_len=None, *, channels=LEG_CHANNELS, single_motor=False):
        self.single_motor = single_motor or channels == SERIAL_TARGET_CHANNELS["motor"]
        data_len = capture_data_len(data_len, single_motor=self.single_motor)
        super().__init__(self.write_frame, data_len)
        self.writer = csv.writer(output)
        if self.single_motor:
            self.writer.writerow(SINGLE_MOTOR_FIELDS)
            return
        if data_len == DEFAULT_DATA_LEN:
            channels = tuple(channels)
            reference = "ref_dq" if channels == WHEEL_CHANNELS else "ref_q"
            columns = [f"{quantity}_{channel}" for quantity in (reference, "q", "dq") for channel in channels]
        else:
            columns = [f"value_{i}" for i in range(data_len // 4 - 1)]
        self.writer.writerow(["time", *columns])

    def write_frame(self, timestamp, values):
        # 单电机直接保存微秒，其他模式将毫秒转为秒。
        csv_time = timestamp if self.single_motor else f"{timestamp // 1000}.{timestamp % 1000:03d}"
        self.writer.writerow([csv_time, *values])

    def status(self):
        return super().status("保存")


# 对应 Locomotion_policy_input（RL_TOF_HISTORY_FRAMES = 0）。
RL_JOINTS = ("left_front", "left_rear", "right_front", "right_rear")
RL_FIELDS = (
    *(f"imu_ang_vel_{axis}" for axis in "xyz"),
    *(f"projected_gravity_{axis}" for axis in "xyz"),
    *(f"fdb_joint_pos_{joint}" for joint in RL_JOINTS),
    *(f"fdb_joint_vel_{joint}" for joint in RL_JOINTS),
    "fdb_wheel_vel_left", "fdb_wheel_vel_right", "leg_length_left", "leg_length_right",
    *(f"actions_{joint}" for joint in RL_JOINTS), "actions_left_wheel", "actions_right_wheel",
    "commands_vx", "commands_yaw_rate", "commands_height", "commands_jump_20", "commands_jump_40",
    "jump_phase_sin", "jump_phase_cos", "jump_phase_half_sin", "jump_phase_half_cos",
)


class RlRecorder:
    payload = struct.Struct(f"<{len(RL_FIELDS)}f")
    tail = struct.pack("<f", math.inf)
    frame_size = payload.size + len(tail)

    def __init__(self, output, sample_rate=RL_SAMPLE_RATE_HZ):
        self.writer = csv.writer(output)
        self.writer.writerow(["time", *RL_FIELDS])
        self.sample_rate = sample_rate
        self.pending = bytearray()
        self.rows = self.discarded_bytes = self.invalid_values = 0
        self.resync = False

    def accept(self, chunk):
        self.pending.extend(chunk)
        while self.resync or len(self.pending) >= self.frame_size:
            # 帧长不符时丢弃到下一个帧尾，避免把错位的 132 字节当成观测。
            if self.resync or self.pending[self.payload.size:self.frame_size] != self.tail:
                end = self.pending.find(self.tail)
                self.resync = end < 0
                if self.resync:
                    # 仅保留可能被拆开的帧尾，避免无效输入无限积累。
                    discard = max(0, len(self.pending) - len(self.tail) + 1)
                else:
                    discard = end + len(self.tail)
                self.discarded_bytes += discard
                del self.pending[:discard]
                if self.resync:
                    return
                continue
            values = self.payload.unpack_from(self.pending)
            del self.pending[:self.frame_size]
            if not all(map(math.isfinite, values)):
                self.invalid_values += 1
                continue
            # JustFloat 无设备时间戳，按完整帧序号估算秒数。
            self.writer.writerow([(self.rows + self.invalid_values) / self.sample_rate, *values])
            self.rows += 1

    def status(self):
        return f"保存 {self.rows} 帧，非法数值 {self.invalid_values}，丢弃 {self.discarded_bytes} 字节"


def receive(port, output, recorder):
    last_report = time.monotonic()
    try:
        while True:
            recorder.accept(port.read(4096))
            now = time.monotonic()
            if now - last_report >= 1.0:
                output.flush()
                print(recorder.status(), flush=True)
                last_report = now
    except KeyboardInterrupt:
        pass
    finally:
        output.flush()
        print(f"采集结束：{recorder.status()}，残留 {len(recorder.pending)} 字节")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=(*SERIAL_TARGET_CHANNELS, "single_motor", "rl"), help="rl 接收 JustFloat 观测，time 按标称频率估算（秒）")
    parser.add_argument("--port", default=DEFAULT_PORT, help="串口，例如 /dev/ttyUSB0 或 COM3")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="波特率，默认 921600")
    parser.add_argument("--data-len", type=int, help="固件 config.data_len，RL 固定 132，单电机默认 20，其余模式默认 28")
    parser.add_argument("--sample-rate-hz", type=int, help="用于估算串口带宽的标称频率，RL 默认 100，单电机默认 1000，其余模式默认 500")
    parser.add_argument("--out", type=Path, help="输出 CSV 路径，默认写入 logs/sysid/采集对象_日期_时间.csv")
    args = parser.parse_args(argv)
    out = args.out
    if out is None:
        prefix = args.target or "serial"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path("logs/sysid") / f"{prefix}_{timestamp}.csv"
    target = "motor" if args.target == "single_motor" else args.target
    channels = SERIAL_TARGET_CHANNELS.get(target, LEG_CHANNELS)
    single_motor = target == "motor"
    if target == "rl":
        if args.data_len not in (None, RlRecorder.payload.size):
            parser.error(f"RL JustFloat 载荷必须为 {RlRecorder.payload.size} 字节")
        frame_size = RlRecorder.frame_size
        default_rate = RL_SAMPLE_RATE_HZ
    else:
        try:
            data_len = capture_data_len(args.data_len, single_motor=single_motor)
        except ValueError as exc:
            parser.error(str(exc))
        frame_size = data_len + 5
        default_rate = SINGLE_MOTOR_SAMPLE_RATE_HZ if single_motor else SAMPLE_RATE_HZ
    sample_rate = args.sample_rate_hz
    if sample_rate is None:
        sample_rate = default_rate
    if sample_rate <= 0:
        parser.error("--sample-rate-hz 必须为正整数")
    minimum_baud = frame_size * sample_rate * 10
    if args.baud < minimum_baud:
        parser.error(f"{sample_rate} Hz、{frame_size} 字节帧、8N1 至少需要 {minimum_baud} 波特率")
    try:
        import serial
    except ImportError:
        parser.exit(1, "缺少 pyserial，请在项目根目录运行 uv sync。\n")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", newline="", encoding="utf-8", buffering=65536) as output:
            with serial.Serial(args.port, args.baud, timeout=0.1) as port:
                print(f"接收 {args.port} @ {args.baud}，标称 {sample_rate} Hz / {frame_size} 字节 → {out}，按 Ctrl+C 保存退出", flush=True)
                if target == "rl":
                    recorder = RlRecorder(output, sample_rate)
                else:
                    recorder = CsvRecorder(output, data_len, channels=channels)
                receive(port, output, recorder)
    except (OSError, ValueError, serial.SerialException) as exc:
        parser.exit(1, f"采集停止：{exc}\n")


if __name__ == "__main__":
    main()
