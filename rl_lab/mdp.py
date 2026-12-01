"""관측·보상·종료·이벤트 항목을 Isaac Lab mdp 이름에 맞춰 모은 모듈.

함수 이름은 ``isaaclab.envs.mdp``와 ``isaaclab_tasks...velocity.mdp``에서 쓰는
이름을 따랐습니다(``base_ang_vel``, ``projected_gravity``, ``joint_pos_rel``,
``track_lin_vel_xy_exp``, ``base_height_exp``, ``flat_orientation_l2``,
``joint_deviation_l1``, ``feet_air_time_positive_biped``, ``feet_slide``,
``joint_pos_limits``, ``action_rate_l2``, ``dof_torques_l2``, ``alive``,
``is_terminated``, ``bad_orientation``, ``root_height_below_minimum``,
``reset_root_state_uniform``, ``reset_joints_by_offset``, ``push_robot``,
``randomize_rigid_body_mass``, ``randomize_rigid_body_material``).

각 함수는 환경 배열의 앞축을 환경 번호로 보고, 모양 ``(num_envs,)``인 배열을
돌려줍니다. 보상 가중치와 dt 곱은 ``RewardManager``가 맡습니다.
"""

from __future__ import annotations

import numpy as np

from . import mathx


def _gravity_w() -> np.ndarray:
    return np.array([0.0, 0.0, -1.0])


# ------------------------------------------------------------------ 관측
def base_ang_vel(env):
    return env.base_ang_vel_w


def base_lin_vel(env):
    return env.base_lin_vel_w


def base_pos_z(env):
    return env.base_pos_w[:, 2]


def projected_gravity(env):
    gravity = np.broadcast_to(_gravity_w(), (env.base_quat_w.shape[0], 3))
    return mathx.quat_apply_inverse(env.base_quat_w, gravity)


def joint_pos_rel(env):
    return env.joint_pos - env.default_joint_pos[None, :]


def joint_vel_rel(env, scale: float = 0.05):
    return env.joint_vel * scale


def last_action(env):
    return env.last_action


def gait_phase(env):
    return env.phase


def generated_commands(env, command_name: str):
    return env.command_manager.get(command_name)[:, None]


def contact_air_time(env, body_name: str):
    return env.contact_air_time(body_name)


# ------------------------------------------------------------------ 보상
def track_lin_vel_xy_exp(env, command_name: str, std: float = 0.5):
    """명령한 평면 속도를 yaw 정렬 좌표에서 추종한 정도(0~1)."""
    command = env.command_manager.get(command_name)
    velocity = mathx.yaw_frame_velocity(env.base_quat_w, env.base_lin_vel_w)
    error = mathx.l2_norm(command[:, :2] - velocity[:, :2])
    return mathx.exp_kernel(error, std)


def track_ang_vel_z_exp(env, command_name: str, std: float = 0.5):
    command = env.command_manager.get(command_name)
    error = (command[:, 2] - env.base_ang_vel_w[:, 2]) ** 2
    return mathx.exp_kernel(error, std)


def base_height_exp(env, target_height: float, std: float = 0.1):
    error = (env.base_pos_w[:, 2] - target_height) ** 2
    return mathx.exp_kernel(error, std)


def flat_orientation_l2(env):
    gravity = projected_gravity(env)
    return mathx.l2_norm(gravity[:, :2])


def joint_deviation_l1(env, joint_mask: np.ndarray | None = None):
    deviation = np.abs(joint_pos_rel(env))
    if joint_mask is not None:
        deviation = deviation[:, joint_mask]
    return deviation.sum(axis=-1)


def joint_pos_limits(env):
    low, high = env.soft_joint_pos_limits[:, 0], env.soft_joint_pos_limits[:, 1]
    out_of_range = np.clip(low[None, :] - env.joint_pos, 0.0, None) + np.clip(env.joint_pos - high[None, :], 0.0, None)
    return out_of_range.sum(axis=-1)


def feet_air_time_positive_biped(env, body_names: list[str], threshold: float = 0.4):
    """발이 threshold보다 오래 떠 있었던 만큼의 스텝을 보상합니다."""
    total = np.zeros(env.num_envs)
    for body in body_names:
        air_time = env.contact_air_time(body)
        contact = env.contact_force(body)[:, 2] > 0.0
        total += np.where(contact, np.clip(air_time - threshold, 0.0, None), 0.0)
    return total / max(len(body_names), 1)


def feet_slide(env, body_names: list[str]):
    total = np.zeros(env.num_envs)
    for body in body_names:
        contact = env.contact_force(body)[:, 2] > 0.0
        velocity = np.linalg.norm(env.body_lin_vel(body)[:, :2], axis=-1)
        total += np.where(contact, velocity, 0.0)
    return total / max(len(body_names), 1)


def action_rate_l2(env):
    return mathx.l2_norm(env.last_action - env.prev_action)


def dof_torques_l2(env, joint_mask: np.ndarray | None = None):
    torques = env.applied_torque
    if joint_mask is not None:
        torques = torques[:, joint_mask]
    return mathx.l2_norm(torques)


def lin_vel_z_l2(env):
    return env.base_lin_vel_w[:, 2] ** 2


def ang_vel_xy_l2(env):
    return mathx.l2_norm(env.base_ang_vel_w[:, :2])


def alive(env):
    return np.ones(env.num_envs)


def is_terminated(env):
    return env.terminated_this_step.astype(np.float64)


# ------------------------------------------------------------------ 종료
def bad_orientation(env, limit_angle: float):
    gravity = projected_gravity(env)
    tilt = np.arccos(np.clip(-gravity[:, 2], -1.0, 1.0))
    return tilt > limit_angle


def root_height_below_minimum(env, minimum_height: float):
    return env.base_pos_w[:, 2] < minimum_height


def base_contact(env, body_name: str):
    return env.contact_force(body_name)[:, 2] > 1.0


def time_out(env):
    return env.episode_length >= env.max_episode_steps


# ------------------------------------------------------------------ 이벤트
def reset_root_state_uniform(env, env_ids, rng, pose_range: dict, velocity_range: dict):
    x = rng.uniform(*pose_range.get("x", (0.0, 0.0)), size=env_ids.size)
    y = rng.uniform(*pose_range.get("y", (0.0, 0.0)), size=env_ids.size)
    yaw = rng.uniform(*pose_range.get("yaw", (0.0, 0.0)), size=env_ids.size)
    z = env.default_root_height + rng.uniform(*pose_range.get("z", (0.0, 0.0)), size=env_ids.size)
    quat = mathx.quat_from_euler_xyz(np.zeros_like(yaw), np.zeros_like(yaw), yaw)
    env.set_root_state(env_ids, np.stack([x, y, z], axis=-1), quat)
    lin = np.zeros((env_ids.size, 3))
    ang = np.zeros((env_ids.size, 3))
    for key, axis in (("x", 0), ("y", 1), ("z", 2)):
        low, high = velocity_range.get(key, (0.0, 0.0))
        if low != high:
            lin[:, axis] = rng.uniform(low, high, size=env_ids.size)
    for key, axis in (("roll", 0), ("pitch", 1), ("yaw", 2)):
        low, high = velocity_range.get(key, (0.0, 0.0))
        if low != high:
            ang[:, axis] = rng.uniform(low, high, size=env_ids.size)
    env.set_root_velocity(env_ids, lin, ang)


def reset_joints_by_offset(env, env_ids, rng, position_range: tuple[float, float], velocity_range=(0.0, 0.0)):
    offsets = rng.uniform(position_range[0], position_range[1], size=(env_ids.size, env.num_joints))
    velocities = rng.uniform(velocity_range[0], velocity_range[1], size=(env_ids.size, env.num_joints))
    positions = env.default_joint_pos[None, :] + offsets
    positions = np.clip(positions, env.soft_joint_pos_limits[:, 0], env.soft_joint_pos_limits[:, 1])
    env.set_joint_state(env_ids, positions, velocities)


def push_robot(env, env_ids, rng, velocity_range: dict):
    """몸통에 한 번의 속도 변화를 줍니다(밀치기)."""
    delta = np.zeros((len(env_ids), 3))
    for key, axis in (("x", 0), ("y", 1), ("z", 2)):
        low, high = velocity_range.get(key, (0.0, 0.0))
        if low != high:
            delta[:, axis] = rng.uniform(low, high, size=len(env_ids))
    env.add_root_velocity(env_ids, delta)


def randomize_rigid_body_mass(env, env_ids, rng, body_names, mass_distribution_params, operation: str = "scale"):
    low, high = mass_distribution_params
    for body in body_names:
        body_id = env.body_id(body)
        current = env.model.body_mass[body_id]
        factor = rng.uniform(low, high, size=env_ids.size)
        if operation == "scale":
            env.model.body_mass[body_id] = current * float(np.mean(factor))
        elif operation == "add":
            env.model.body_mass[body_id] = current + float(np.mean(factor))
        else:
            raise ValueError(f"지원하지 않는 operation: {operation}")


def randomize_rigid_body_material(env, env_ids, rng, friction_range, restitution_range=(0.0, 0.0)):
    low, high = friction_range
    env.geom_friction_scale = rng.uniform(low, high, size=(env_ids.size, 1))
    env.set_ground_friction(float(np.mean(env.geom_friction_scale)))
