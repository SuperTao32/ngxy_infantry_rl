"""在 MuJoCo 里先升高再起步，按首次触台时刻对齐左右腿的目标与反馈。"""

import argparse
import csv
from itertools import product
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from src.genesis.tools.run_utils import load_run_configs
from src.genesis.utils.kinematics import compute_leg_angle
from src.mujoco.__main__ import PROJECT_ROOT, _load_policy, _tof_observation_enabled
from src.mujoco.pose import MujocoProbePose
from src.mujoco.simulation import MujocoSimulation


APPROACH_S = 4.
AFTER_CONTACT_S = 2.
LEG_WINDOW_S = .35


def forward_command(speed, elapsed, interval):
    """起步前保持静止。可模拟键盘逐次增加 0.5 m/s 的操作。"""
    if elapsed < 0:
        return 0.0
    return speed if not interval else min(speed, 0.5 * (1 + elapsed // interval))


def step_contacts(env, step):
    """按连杆合计台阶接触力，忽略仅接近、尚未受力的碰撞点。"""
    forces = {}
    wrench = np.empty(6)
    for index, contact in enumerate(env.data.contact):
        a, b = contact.geom
        if step not in (a, b):
            continue
        body = env.model.geom_bodyid[b if a == step else a]
        mujoco.mj_contactForce(env.model, env.data, index, wrench)
        force = wrench[:3] @ contact.frame.reshape(3, 3)
        forces[body] = forces.get(body, 0.) + force * (1 if a == step else -1)
    return {body: np.linalg.norm(force) for body, force in forces.items()}


def leg_state(env):
    # 直接记录有符号的前后电机目标角差，避免把过零后的收腿指令误读成伸腿。
    front, rear = env.leg_front_joint_indices, env.leg_rear_joint_indices
    angles = torch.cat((env.joint_pos, env.target_joint_pos))
    swing, target_swing = torch.rad2deg(compute_leg_angle(angles, front, rear))
    target_gap = angles[1, list(front)] - angles[1, list(rear)]
    return torch.stack((env.measured_leg_length[0], swing, target_gap, target_swing)).numpy()


def leg_metrics(history, dt):
    """第一帧是触台前一拍，随后是触台拍及后续 350 ms。"""
    result = {}
    if not history:
        history = [np.full((4, 2), np.nan)] * 2
    before = history[0]
    after = np.asarray(history[1:])
    drop = before - after

    def onset_ms(mask):
        indices = np.flatnonzero(mask)
        return indices[0] * dt * 1000 if indices.size else np.nan

    early_min = np.min(after[:1 + round(.12 / dt)], axis=0)
    minimum, maximum = np.min(after, axis=0), np.max(after, axis=0)
    for i, side in enumerate(("left", "right")):
        result.update({
            f"{side}_target_gap_drop_0.2rad_ms": onset_ms(drop[:, 2, i] >= .2),
            f"{side}_retract_2cm_ms": onset_ms(drop[:, 0, i] >= .02),
            f"{side}_retract_120ms_m": before[0, i] - early_min[0, i],
            f"{side}_retract_m": before[0, i] - minimum[0, i],
            f"{side}_swing_deg": maximum[1, i],
            f"{side}_target_gap_drop_120ms_rad": before[2, i] - early_min[2, i],
            f"{side}_target_gap_drop_rad": before[2, i] - minimum[2, i],
            f"{side}_target_swing_deg": maximum[3, i],
        })
    return result


@torch.inference_mode()
def trial(env, policy, start_pose, distance, speed, height, yaw, wait, key_interval, seed):
    cfg = env.env_cfg["terrain_cross"]
    dt = env.dt
    step = env.model.geom("sim2sim_step")
    wheels = [env.model.body(name).id for name in env.env_cfg["wheel_link_names"]]
    torch.manual_seed(seed)
    policy.reset()
    qpos = start_pose.copy()
    base = qpos[env.base_qpos]
    base[0] = -distance
    half = math.radians(yaw) / 2
    base[3:] = (math.cos(half), 0., 0., math.sin(half))
    env.commands[0] = torch.tensor([0., 0., height])
    env.place(qpos)

    aligned = stable = 0
    go = hit = None
    first = ""
    approach_v = approach_height = None
    history = []
    reached = passed = False
    interval = max(1, round(key_interval / dt)) if key_interval else 0
    leg_steps = round(LEG_WINDOW_S / dt)
    wheel_threshold = env.env_cfg["wheel_contact_force_threshold"]
    body_threshold = env.env_cfg["base_contact_force_threshold"]
    hold = max(1, math.ceil(cfg["success_hold_s"] / dt - 1e-9))
    min_cos = math.cos(math.radians(cfg["max_tilt_deg"]))
    for k in range(math.ceil((cfg["align_timeout_s"] + wait + APPROACH_S + AFTER_CONTACT_S) / dt)):
        if go is not None:
            env.commands[0, 0] = forward_command(speed, k - go, interval)
            env._update_observations()
        if hit is None:
            previous = leg_state(env)
            vx, z = float(env.data.qvel[0]), float(env.data.xpos[env.base, 2])
        env.step(policy(env.get_observations()))
        if go is None:
            in_range = abs(env.data.xpos[env.base, 2] - height) <= cfg["align_height_tolerance_m"]
            aligned = aligned + 1 if in_range else 0
            if aligned * dt >= cfg["align_hold_s"]:
                go = k + 1 + round(wait / dt)
            elif (k + 1) * dt >= cfg["align_timeout_s"]:
                break
            continue
        forces = step_contacts(env, step.id)
        contacts = {j for j, f in forces.items() if f > (wheel_threshold if j in wheels else body_threshold)}
        if hit is None and contacts:
            hit = k
            approach_v, approach_height = vx, z
            first = "+".join(env.model.body(j).name for j in sorted(contacts))
            history.append(previous)
        if hit is not None and k - hit <= leg_steps:
            history.append(leg_state(env))

        pos = env.data.xpos[wheels]
        upright = env.data.xmat[env.base, 8] >= min_cos
        beyond = (pos[:, 0] >= cfg["finish_distance_m"]).all() and (np.abs(pos[:, 1]) < step.size[1]).all()
        # 双轮都在台面受力，且没有基座或腿部触台。
        if upright and beyond and contacts == set(wheels):
            reached = True
            stable += 1
        else:
            stable = 0
        passed |= stable >= hold
        if hit is not None and (k - hit >= round(AFTER_CONTACT_S / dt) or (passed and k - hit >= leg_steps)):
            break
        if hit is None and (k - go) * dt >= APPROACH_S:
            break
    return dict(distance_m=distance, speed_m_s=speed, height_m=height, yaw_deg=yaw, wait_s=wait, key_interval_s=key_interval,
                seed=seed, start_s=None if go is None else go * dt, contact_s=None if hit is None else (hit + 1) * dt,
                first_contact=first, approach_vx_m_s=approach_v, approach_height_m=approach_height,
                reached=int(reached), stable=int(passed), **leg_metrics(history, dt))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--distance", type=float, nargs="+", default=[.7, 1., 1.2], help="初始距离，m")
    parser.add_argument("--speed", type=float, nargs="+", default=[1.5, 2., 2.5], help="前进指令，m/s")
    parser.add_argument("--height", type=float, nargs="+", help="目标车高，m，默认使用存档中 stairs_up 的上限")
    parser.add_argument("--yaw", type=float, nargs="+", default=[0.], help="初始偏航角，度，不主动回正")
    parser.add_argument("--wait", type=float, nargs="+", default=[0.], help="车高稳定后的额外等待，s")
    parser.add_argument("--key-interval", type=float, nargs="+", default=[0.], help="每次加速 0.5 m/s 的间隔，s，0 为直接给速")
    parser.add_argument("--seed", type=int, nargs="+", default=[42])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"输出文件已存在，请换一个路径 {args.output}")
    cfg = load_run_configs(args.checkpoint_path.parent)
    ec = cfg["env_cfg"]
    if args.height is None:
        args.height = [ec["terrain_cross"]["terrains"]["stairs_up"]["commands"]["base_height_range"][1]]
    if any(not 0 < x < math.inf for x in args.distance + args.speed + args.height):
        parser.error("距离、速度和高度必须是正的有限数")
    if any(not 0 <= x < math.inf for x in args.wait + args.key_interval) or not all(map(math.isfinite, args.yaw)):
        parser.error("偏航角和时间必须有限，时间不能为负")
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
    model = PROJECT_ROOT / ec["robot_mjcf"]
    env = MujocoSimulation(model, ec, cfg["obs_cfg"], cfg["command_cfg"], scene="stairs_up",
                           tof_observation_enabled=_tof_observation_enabled(cfg, saved))
    policy = _load_policy(saved, env, cfg["train_cfg"])
    MujocoProbePose(env, model).reset()
    start = env.data.qpos.copy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = reached = passed = 0
    with args.output.open("x", newline="") as stream:
        for case in product(args.distance, args.speed, args.height, args.yaw, args.wait, args.key_interval, args.seed):
            row = trial(env, policy, start, *case)
            if not count:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            count += 1
            reached += row["reached"]
            passed += row["stable"]
    print(f"{args.checkpoint_path}  上台 {reached}/{count}  连续稳定 {passed}/{count}  {args.output}")


if __name__ == "__main__":
    main()
