"""막대 균형(cart-pole) 환경: 보상 설계·종료·도메인 랜덤화를 함께 확인합니다.

카트를 좌우로 밀어 막대를 세운 채로 목표 위치에 머무르는 과제입니다. 학습은
PPO가 맡고, 환경은 Isaac Lab의 manager 구조(관측·보상·종료·이벤트·명령)를 그대로
씁니다. 에피소드마다 막대 질량·바닥 마찰·초기 각도·밀치기가 달라지므로, 학습이
끝난 정책이 랜덤화 폭 안에서도 서 있는지 따로 잴 수 있습니다.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from .. import mathx, mdp
from ..managers import (
    CommandManager,
    CommandRange,
    EventManager,
    EventTerm,
    ObsGroup,
    ObservationManager,
    ObsTerm,
    RewardManager,
    RewardTerm,
    TerminationManager,
    TerminationTerm,
)
from ..randomization import DomainRandomizationCfg
from .base import MujocoVecEnv

MODEL_PATH = str(Path(__file__).resolve().parents[2] / "models" / "cart_pole.xml")


class CartPoleEnv(MujocoVecEnv):
    model_path = MODEL_PATH
    frame_skip = 4
    root_body_name = "cart"

    def __init__(
        self,
        num_envs: int = 64,
        seed: int = 0,
        max_episode_steps: int = 500,
        randomization: DomainRandomizationCfg | None = None,
        observation_noise: float = 0.01,
        push_interval_s: float = 1.5,
    ):
        self.randomization = randomization or DomainRandomizationCfg()
        self.observation_noise = observation_noise
        self.push_interval_s = push_interval_s
        super().__init__(num_envs, max_episode_steps, seed)
        self.num_joints = 2
        self.default_joint_pos = np.zeros(2)
        self.soft_joint_pos_limits = np.array([[-2.0, 2.0], [-3.0, 3.0]])
        self.joint_pos = np.zeros((self.num_envs, 2))
        self.joint_vel = np.zeros((self.num_envs, 2))
        self.applied_torque = np.zeros((self.num_envs, 1))
        self._pole_body = self.body_id("pole")

        self.observation_manager = ObservationManager(
            {
                "policy": ObsGroup(
                    terms={
                        "base_pos": ObsTerm(lambda env: env.base_pos_w[:, :1] / 1.5),
                        "base_lin_vel": ObsTerm(lambda env: env.base_lin_vel_w[:, :1] / 2.0),
                        "pole_sin": ObsTerm(lambda env: np.sin(env.joint_pos[:, 1:2])),
                        "pole_cos": ObsTerm(lambda env: np.cos(env.joint_pos[:, 1:2])),
                        "pole_rate": ObsTerm(lambda env: env.joint_vel[:, 1:2] / 4.0),
                        "command": ObsTerm(lambda env: env.command_manager.get("cart_velocity") / 0.5),
                    },
                    enable_corruption=observation_noise > 0.0,
                )
            }
        )
        self.reward_manager = RewardManager(
            {
                "upright": RewardTerm(
                    lambda env: mathx.exp_kernel(env.joint_pos[:, 1] ** 2, 0.20), weight=1.0
                ),
                "command_tracking": RewardTerm(
                    lambda env: mathx.exp_kernel(
                        (env.command_manager.get("x") - env.base_lin_vel_w[:, 0]) ** 2, 0.25
                    ),
                    weight=1.0,
                ),
                "action_rate": RewardTerm(mdp.action_rate_l2, weight=-0.02),
                "alive": RewardTerm(mdp.alive, weight=0.2),
                "terminated": RewardTerm(mdp.is_terminated, weight=-200.0),
            },
            dt=self.dt,
        )
        self.termination_manager = TerminationManager(
            {
                "pole_fell": TerminationTerm(lambda env: np.abs(env.joint_pos[:, 1]) > 0.7),
                "cart_left": TerminationTerm(lambda env: np.abs(env.base_pos_w[:, 0]) > 1.9),
                "time_out": TerminationTerm(mdp.time_out, time_out=True),
            }
        )
        rng = np.random.default_rng(seed + 1)
        self.command_manager = CommandManager(
            "cart_velocity",
            {"x": CommandRange(-0.5, 0.5)},
            num_envs,
            rng,
            resampling_time_s=2.5,
            standing_probability=0.2,
        )
        self.event_manager = EventManager(
            {
                "reset_pole": EventTerm(self._reset_pole, mode="reset"),
                "randomize_pole_mass": EventTerm(self._randomize_mass, mode="reset"),
                "randomize_friction": EventTerm(self._randomize_friction, mode="reset"),
                "push_cart": EventTerm(
                    self._push_cart, mode="interval", interval_range_s=(push_interval_s * 0.6, push_interval_s * 1.4)
                ),
            },
            num_envs,
            rng,
        )
        self.event_manager.apply(self, "startup")
        self._observation_dim = self.observation_manager.compute(self, "policy").shape[1]
        self._noise_rng = np.random.default_rng(seed + 2)
    @property
    def observation_dim(self) -> int:
        return self._observation_dim

    @property
    def action_dim(self) -> int:
        return 1

    # ------------------------------------------------------------------ 이벤트
    def _reset_pole(self, env, env_ids: np.ndarray, rng: np.random.Generator) -> None:
        for env_id in env_ids:
            data = env.datas[int(env_id)]
            angle = rng.uniform(-0.12, 0.12)
            data.qpos[:] = [rng.uniform(-0.2, 0.2), angle]
            data.qvel[:] = rng.uniform(-0.05, 0.05, size=2)
            mujoco.mj_forward(env.models[int(env_id)], data)
            env._sync_base(int(env_id))
            env._sync_joints(int(env_id))

    def _randomize_mass(self, env, env_ids: np.ndarray, rng: np.random.Generator) -> None:
        for env_id in env_ids:
            scale = rng.uniform(*self.randomization.mass_scale.scaled(self.randomization.scale))
            env.models[int(env_id)].body_mass[env._pole_body] = 0.9 * scale

    def _randomize_friction(self, env, env_ids: np.ndarray, rng: np.random.Generator) -> None:
        for env_id in env_ids:
            value = rng.uniform(*self.randomization.ground_friction.scaled(self.randomization.scale))
            env.models[int(env_id)].geom_friction[env.geom_id("floor"), 0] = value
            env.models[int(env_id)].dof_damping[0] = max(0.02, 0.08 * value)

    def _push_cart(self, env, env_ids: np.ndarray, rng: np.random.Generator) -> None:
        for env_id in env_ids:
            magnitude = rng.uniform(*self.randomization.push_velocity.scaled(self.randomization.scale))
            direction = rng.choice([-1.0, 1.0])
            env.datas[int(env_id)].qvel[0] += direction * magnitude

    # ------------------------------------------------------------------ 루프
    def _reset_env(self, index: int) -> None:
        model, data = self.models[index], self.datas[index]
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        self.event_manager.apply(self, "reset", np.array([index]))
        self.command_manager.sample(np.array([index]))
        self.episode_seconds[index] = 0.0
        self.last_action[index] = 0.0
        self.prev_action[index] = 0.0
        self.terminated_this_step[index] = False
        self._sync_base(index)
        self._sync_joints(index)

    def _apply_action(self, index: int, action: np.ndarray) -> None:
        self.prev_action[index] = self.last_action[index]
        self.last_action[index] = np.clip(action, -1.0, 1.0)
        self.datas[index].ctrl[:] = np.clip(action, -1.0, 1.0)
        self._advance(index)
        self._sync_base(index)
        self._sync_joints(index)
        self.episode_seconds[index] += self.dt

    def _after_env_step(self) -> None:
        self.command_manager.step(self.dt)
        self.event_manager.step_intervals(self, self.dt)

    def _metrics(self, index: int) -> dict[str, float]:
        return {
            "upright": float(abs(self.joint_pos[index, 1]) < 0.25),
            "pole_angle_deg": float(np.degrees(abs(self.joint_pos[index, 1]))),
            "velocity_error": float(abs(self.base_lin_vel_w[index, 0] - self.command_manager.command[index, 0])),
        }
