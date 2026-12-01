"""두 발로 서기: 관측·보상·종료·이벤트를 manager로 나눈 휴머노이드 서기 환경.

Isaac Lab의 ``Isaac-Velocity-Flat-G1`` 계열 과제와 같은 구성입니다. 관측에는
중력 방향(projected gravity), 몸통 각속도, 무게중심 높이, 관절 위치·속도, 보행
위상이 들어가고, 보상에는 높이 유지·수평 자세·관절 편차·발 공중 보상·생존이
들어갑니다. 여기서는 서기 자세를 PD와 자세 피드백으로 잡는 스크립트 정책을
써서, 같은 보상식이 실제로 어떤 값을 내는지와 밀치기를 버티는지를 확인합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .. import mdp
from ..managers import (
    ActionManager,
    EventManager,
    EventTerm,
    JointPositionAction,
    ObsGroup,
    ObservationManager,
    ObsTerm,
    RewardManager,
    RewardTerm,
    TerminationManager,
    TerminationTerm,
)
from ..phase import GaitPhase
from ..randomization import DomainRandomizationCfg
from .base import MujocoVecEnv

MODEL_PATH = str(Path(__file__).resolve().parents[2] / "models" / "biped_stand.xml")
JOINT_NAMES = [
    "left_hip_pitch",
    "left_knee",
    "left_ankle_pitch",
    "right_hip_pitch",
    "right_knee",
    "right_ankle_pitch",
]
FEET = ["left_foot", "right_foot"]
TARGET_HEIGHT = 0.92


class BipedStandEnv(MujocoVecEnv):
    model_path = MODEL_PATH
    frame_skip = 5
    tracked_bodies = tuple(FEET)
    share_model = True

    def __init__(
        self,
        num_envs: int = 16,
        seed: int = 0,
        max_episode_steps: int = 1000,
        randomization: DomainRandomizationCfg | None = None,
        push_interval_s: tuple[float, float] = (1.5, 3.0),
    ):
        self.randomization = randomization or DomainRandomizationCfg()
        super().__init__(num_envs, max_episode_steps, seed)
        self.num_joints = len(JOINT_NAMES)
        self.default_joint_pos = np.array([-0.05, 0.10, -0.05, -0.05, 0.10, -0.05])
        self.soft_joint_pos_limits = np.array(
            [[-1.4, 1.2], [-2.3, 0.1], [-0.9, 0.7]] * 2
        )
        self.joint_pos = np.tile(self.default_joint_pos, (self.num_envs, 1))
        self.joint_vel = np.zeros((self.num_envs, self.num_joints))
        self.applied_torque = np.zeros((self.num_envs, self.num_joints))
        self.last_action = np.zeros((self.num_envs, self.num_joints))
        self.prev_action = np.zeros((self.num_envs, self.num_joints))
        self.phase_generator = GaitPhase(period_s=1.0)
        self.phase = np.zeros((self.num_envs, 2))
        self.contact_schedule_error = np.zeros(self.num_envs)
        self.default_root_height = TARGET_HEIGHT
        self._noise_rng = np.random.default_rng(seed + 5)

        self.observation_manager = ObservationManager(
            {
                "policy": ObsGroup(
                    terms={
                        "projected_gravity": ObsTerm(mdp.projected_gravity),
                        "base_ang_vel": ObsTerm(mdp.base_ang_vel, scale=0.25),
                        "base_lin_vel": ObsTerm(mdp.base_lin_vel, scale=0.5),
                        "base_height": ObsTerm(mdp.base_pos_z),
                        "joint_pos_rel": ObsTerm(mdp.joint_pos_rel),
                        "joint_vel_rel": ObsTerm(mdp.joint_vel_rel),
                        "phase": ObsTerm(mdp.gait_phase),
                    },
                    enable_corruption=True,
                )
            }
        )
        self.reward_manager = RewardManager(
            {
                "base_height": RewardTerm(mdp.base_height_exp, weight=2.0, params={"target_height": TARGET_HEIGHT, "std": 0.08}),
                "flat_orientation": RewardTerm(mdp.flat_orientation_l2, weight=-2.0),
                "joint_deviation": RewardTerm(mdp.joint_deviation_l1, weight=-0.08),
                "feet_air_time": RewardTerm(
                    mdp.feet_air_time_positive_biped, weight=0.4, params={"body_names": FEET, "threshold": 0.3}
                ),
                "action_rate": RewardTerm(mdp.action_rate_l2, weight=-0.01),
                "alive": RewardTerm(mdp.alive, weight=1.0),
                "terminated": RewardTerm(mdp.is_terminated, weight=-200.0),
            },
            dt=self.dt,
        )
        self.termination_manager = TerminationManager(
            {
                "bad_orientation": TerminationTerm(mdp.bad_orientation, params={"limit_angle": 0.7}),
                "low_height": TerminationTerm(mdp.root_height_below_minimum, params={"minimum_height": 0.5}),
                "time_out": TerminationTerm(mdp.time_out, time_out=True),
            }
        )
        rng = np.random.default_rng(seed + 6)
        self.action_manager = ActionManager(
            {"joint_pos": JointPositionAction("joint_pos", self.default_joint_pos, scale=0.4)}
        )
        self.event_manager = EventManager(
            {
                "reset_root": EventTerm(
                    mdp.reset_root_state_uniform,
                    mode="reset",
                    params={
                        "pose_range": {"x": (-0.1, 0.1), "y": (-0.05, 0.05), "yaw": (-0.4, 0.4)},
                        "velocity_range": {},
                    },
                ),
                "reset_joints": EventTerm(
                    mdp.reset_joints_by_offset,
                    mode="reset",
                    params={"position_range": (-0.06, 0.06), "velocity_range": (-0.05, 0.05)},
                ),
                "push_robot": EventTerm(
                    mdp.push_robot,
                    mode="interval",
                    params={"velocity_range": {"x": (-0.6, 0.6)}},
                    interval_range_s=push_interval_s,
                ),
            },
            num_envs,
            rng,
        )
        self.event_manager.apply(self, "startup")
        self._observation_dim = self.observation_manager.compute(self, "policy").shape[1]

    @property
    def observation_dim(self) -> int:
        return self._observation_dim

    @property
    def action_dim(self) -> int:
        return self.num_joints

    # ------------------------------------------------------------------ 이벤트
    def _reset_env(self, index: int) -> None:
        data = self.datas[index]
        data.qpos[:] = 0.0
        data.qpos[2] = self.default_root_height
        data.qpos[3] = 1.0
        data.qpos[7:] = self.default_joint_pos
        data.qvel[:] = 0.0
        data.ctrl[:] = self.default_joint_pos
        mujoco.mj_forward(self.models[index], data)
        self.event_manager.apply(self, "reset", np.array([index]))
        self.episode_seconds[index] = 0.0
        self.last_action[index] = 0.0
        self.prev_action[index] = 0.0
        self.terminated_this_step[index] = False
        self.spawn_position[index] = self.base_pos_w[index]
        self._sync_base(index)
        self._sync_joints(index)

    def _apply_action(self, index: int, action: np.ndarray) -> None:
        self.prev_action[index] = self.last_action[index]
        self.last_action[index] = np.clip(action, -1.0, 1.0)
        target = self.action_manager.process(np.atleast_2d(action))["joint_pos"][0]
        self.datas[index].ctrl[:] = np.clip(
            target, self.soft_joint_pos_limits[:, 0], self.soft_joint_pos_limits[:, 1]
        )
        self._advance(index)
        self._sync_base(index)
        self._sync_joints(index)
        self.episode_seconds[index] += self.dt
        self.phase[index] = self.phase_generator.signal(np.array([self.episode_seconds[index]]))[0]
        self.distance_from_spawn[index] = float(
            np.linalg.norm(self.base_pos_w[index, :2] - self.spawn_position[index, :2])
        )

    def _after_env_step(self) -> None:
        self.event_manager.step_intervals(self, self.dt)

    def _metrics(self, index: int) -> dict[str, float]:
        gravity = mdp.projected_gravity(self)
        tilt = float(np.degrees(np.arccos(np.clip(-gravity[index, 2], -1.0, 1.0))))
        left = float(self.contact_force("left_foot")[index, 2])
        right = float(self.contact_force("right_foot")[index, 2])
        return {
            "upright": float(tilt < 20.0),
            "tilt_deg": tilt,
            "height_m": float(self.base_pos_w[index, 2]),
            "double_support": float(left > 0.0 and right > 0.0),
        }


@dataclass
class ScriptedBalanceConfig:
    """관측 순서: gravity(3) · 각속도(3) · 선속도(3) · 높이(1) · 관절(6) · 관절속도(6) · 위상(2)."""

    ankle_kp: float = 2.0
    ankle_kd: float = 0.6
    ankle_vel_gain: float = 0.4
    hip_kp: float = 0.0
    hip_kd: float = 0.0
    knee_phase_gain: float = 0.0


class ScriptedBalancePolicy:
    """관측만 보고 관절 목표를 내는 자세 피드백 정책.

    발목 목표는 몸통 기울기(중력 방향 x), 각속도 y, 전진 속도의 세 항으로 만듭니다.
    세 항의 부호와 크기는 밀치기 실험에서 생존율이 가장 높은 조합을 고른 값입니다.
    무릎은 보행 위상 sin 값에 맞춰 좌우를 반대로 조금씩 굽혀, 위상 신호가 접지력
    분배로 이어지는지 확인할 수 있게 했습니다.
    """

    def __init__(self, cfg: ScriptedBalanceConfig | None = None, action_scale: float = 0.4):
        self.cfg = cfg or ScriptedBalanceConfig()
        self.action_scale = action_scale

    def act(self, obs: np.ndarray, deterministic: bool = True, rng: np.random.Generator | None = None) -> np.ndarray:
        cfg = self.cfg
        gravity = obs[:, 0:3]
        ang_vel = obs[:, 3:6]
        lin_vel = obs[:, 6:9]
        phase = obs[:, -2]
        tilt = gravity[:, 0]
        rate = ang_vel[:, 1]
        speed = lin_vel[:, 0]
        ankle = cfg.ankle_kp * tilt + cfg.ankle_kd * rate + cfg.ankle_vel_gain * speed
        hip = -(cfg.hip_kp * tilt + cfg.hip_kd * rate)
        knee = cfg.knee_phase_gain * phase
        target = np.zeros((obs.shape[0], 6))
        target[:, 0] = hip
        target[:, 1] = knee
        target[:, 2] = ankle
        target[:, 3] = hip
        target[:, 4] = -knee
        target[:, 5] = ankle
        return target / self.action_scale
