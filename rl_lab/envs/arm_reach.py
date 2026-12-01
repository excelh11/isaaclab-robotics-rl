"""3축 팔의 목표 추종(강화학습)과 파지·적재(역기구학 스크립트).

``ArmReachEnv``는 Isaac Lab에서 ``Isaac-Reach-Franka`` 계열 과제가 하는 일을 작은
팔로 옮긴 것입니다. 관측은 관절 상태와 손끝 위치, 목표 위치이고 보상은 손끝-목표
거리에 지수 커널을 씌운 값입니다.

``ArmPickPlace``는 학습 없이 미분 역기구학만으로 파지(Pick)와 적재(Place)를
수행합니다. Isaac Lab의 ``DifferentialIKController``와 같은 감쇠 최소자승 식을
쓰고, 손끝이 목표에 도달한 거리를 밀리미터 단위로 기록합니다. 이 장면에는 손가락이
없으므로 큐브를 집는 동안에는 큐브를 손끝에 붙여 두고(파지 고정), 트레이 위에서
놓는 순간 자유낙하시킵니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .. import mathx, mdp
from ..ik import DifferentialIKController, DifferentialIKControllerCfg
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
from .base import MujocoVecEnv

MODEL_PATH = str(Path(__file__).resolve().parents[2] / "models" / "arm3_pick_place.xml")
JOINT_NAMES = ["joint1", "joint2", "joint3"]
TARGET_LOW = np.array([0.25, 0.28])
TARGET_HIGH = np.array([0.45, 0.52])
CUBE_QPOS = slice(3, 10)
TRAY_CENTER = np.array([0.56, 0.0])


class ArmReachEnv(MujocoVecEnv):
    model_path = MODEL_PATH
    frame_skip = 10
    share_model = True

    def __init__(self, num_envs: int = 64, seed: int = 0, max_episode_steps: int = 100, observation_noise: float = 0.01):
        super().__init__(num_envs, max_episode_steps, seed)
        self.num_joints = len(JOINT_NAMES)
        self.default_joint_pos = np.array([0.43, 0.19, 2.11])
        self.soft_joint_pos_limits = np.array([[-2.6, 2.6], [-2.4, 2.4], [-2.4, 2.4]])
        self.joint_pos = np.tile(self.default_joint_pos, (self.num_envs, 1))
        self.joint_vel = np.zeros((self.num_envs, self.num_joints))
        self.applied_torque = np.zeros((self.num_envs, self.num_joints))
        self.last_action = np.zeros((self.num_envs, self.num_joints))
        self.prev_action = np.zeros((self.num_envs, self.num_joints))
        self.tcp_pos = np.zeros((self.num_envs, 3))
        self.target = np.zeros((self.num_envs, 2))
        self._tcp_site = self.site_id("tcp")
        self._noise_rng = np.random.default_rng(seed + 3)

        self.observation_manager = ObservationManager(
            {
                "policy": ObsGroup(
                    terms={
                        "joint_pos": ObsTerm(lambda env: env.joint_pos),
                        "joint_vel": ObsTerm(lambda env: env.joint_vel * 0.05),
                        "tcp_pos": ObsTerm(lambda env: env.tcp_plane()),
                        "target_rel": ObsTerm(lambda env: env.target - env.tcp_plane()),
                    },
                    enable_corruption=observation_noise > 0.0,
                )
            }
        )
        self.reward_manager = RewardManager(
            {
                "position": RewardTerm(lambda env: mathx.exp_kernel(env.tcp_goal_error() ** 2, 0.15), weight=1.0),
                "distance": RewardTerm(lambda env: env.tcp_goal_error(), weight=-2.0),
                "joint_vel": RewardTerm(lambda env: mathx.l2_norm(env.joint_vel) * 0.02, weight=-0.05),
                "action_rate": RewardTerm(mdp.action_rate_l2, weight=-0.02),
                "alive": RewardTerm(mdp.alive, weight=0.1),
            },
            dt=self.dt,
        )
        self.termination_manager = TerminationManager({"time_out": TerminationTerm(mdp.time_out, time_out=True)})
        rng = np.random.default_rng(seed + 4)
        self.action_manager = ActionManager(
            {"joint_pos": JointPositionAction("joint_pos", self.default_joint_pos, scale=0.25)}
        )
        self.event_manager = EventManager({"reset_joints": EventTerm(self._reset_joints, mode="reset")}, num_envs, rng)
        self._observation_dim = self.observation_manager.compute(self, "policy").shape[1]

    @property
    def observation_dim(self) -> int:
        return self._observation_dim

    @property
    def action_dim(self) -> int:
        return self.num_joints

    # ------------------------------------------------------------------ 계산
    def tcp_plane(self) -> np.ndarray:
        return self.tcp_pos[:, [0, 2]]

    def tcp_goal_error(self) -> np.ndarray:
        return np.linalg.norm(self.target - self.tcp_plane(), axis=-1)

    def _update_tcp(self, index: int) -> None:
        self.tcp_pos[index] = self.datas[index].site_xpos[self._tcp_site]

    # ------------------------------------------------------------------ 이벤트
    def _reset_joints(self, env, env_ids: np.ndarray, rng: np.random.Generator) -> None:
        for env_id in env_ids:
            data = env.datas[int(env_id)]
            data.qpos[:] = 0.0
            data.qvel[:] = 0.0
            data.qpos[:3] = env.default_joint_pos + rng.uniform(-0.10, 0.10, size=3)
            mujoco.mj_forward(env.models[int(env_id)], data)
            env._sync_base(int(env_id))
            env._sync_joints(int(env_id))
            env._update_tcp(int(env_id))
            env.target[int(env_id)] = rng.uniform(TARGET_LOW, TARGET_HIGH)

    # ------------------------------------------------------------------ 루프
    def _reset_env(self, index: int) -> None:
        self.datas[index].ctrl[:] = self.default_joint_pos
        self.event_manager.apply(self, "reset", np.array([index]))
        self.episode_seconds[index] = 0.0
        self.last_action[index] = 0.0
        self.prev_action[index] = 0.0

    def _apply_action(self, index: int, action: np.ndarray) -> None:
        self.prev_action[index] = self.last_action[index]
        self.last_action[index] = np.clip(action, -1.0, 1.0)
        target = self.action_manager.process(np.atleast_2d(action))["joint_pos"][0]
        self.datas[index].ctrl[:] = np.clip(target, self.soft_joint_pos_limits[:, 0], self.soft_joint_pos_limits[:, 1])
        self._advance(index)
        self._sync_base(index)
        self._sync_joints(index)
        self._update_tcp(index)
        self.episode_seconds[index] += self.dt

    def _metrics(self, index: int) -> dict[str, float]:
        error = float(self.tcp_goal_error()[index])
        return {"goal_error_mm": error * 1000.0, "success": float(error < 0.02)}


@dataclass
class PickPlaceResult:
    success: bool
    final_error_mm: float
    steps: int
    cube_position: tuple[float, float, float]
    tray_offset_mm: float
    ik_iterations: int
    grasped: bool


class ArmPickPlace:
    """미분 역기구학으로 큐브를 집어 트레이에 놓는 스크립트 실행기."""

    def __init__(self, seed: int = 0, lambda_val: float = 0.02):
        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        self.ik_model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.ik_data = mujoco.MjData(self.ik_model)
        self.rng = np.random.default_rng(seed)
        self.tcp_site = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp"))
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="position",
                use_relative_mode=False,
                ik_method="dls",
                ik_params={"lambda_val": lambda_val, "k_val": 0.5},
            ),
            num_envs=1,
            action_dim=3,
        )
        self.joint_low = np.array([-2.6, -2.4, -2.4])
        self.joint_high = np.array([2.6, 2.4, 2.4])
        self.ik_iterations = 0
        self.attached = False

    # -------------------------------------------------------------- 역기구학
    def jacobian(self, data: mujoco.MjData | None = None, model: mujoco.MjModel | None = None) -> np.ndarray:
        data = self.ik_data if data is None else data
        model = self.ik_model if model is None else model
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, self.tcp_site)
        return np.concatenate([jacp[:, :3], jacr[:, :3]], axis=0)

    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    def tcp_quat(self) -> np.ndarray:
        return mathx.rotmat_to_quat(self.data.site_xmat[self.tcp_site].reshape(1, 3, 3))[0]

    def solve(self, target_pos: np.ndarray, iterations: int = 80) -> np.ndarray:
        """운동학만 쓰는 복사본에서 목표 관절각을 풀어 돌려줍니다."""
        self.ik_data.qpos[:] = self.data.qpos[:]
        self.ik_data.qvel[:] = 0.0
        mujoco.mj_forward(self.ik_model, self.ik_data)
        command = np.asarray(target_pos, dtype=np.float64)[None, :]
        quat = mathx.rotmat_to_quat(self.ik_data.site_xmat[self.tcp_site].reshape(1, 3, 3))
        q = self.ik_data.qpos[:3].copy()
        for _ in range(iterations):
            pos = self.ik_data.site_xpos[self.tcp_site][None, :]
            self.ik.set_command(command, pos, quat)
            q_des = self.ik.compute(pos, quat, self.jacobian()[None, :, :], q[None, :])[0]
            q = np.clip(q + np.clip(q_des - q, -0.08, 0.08), self.joint_low, self.joint_high)
            self.ik_data.qpos[:3] = q
            mujoco.mj_forward(self.ik_model, self.ik_data)
            self.ik_iterations += 1
        return q.copy()

    def _physics(self, steps: int) -> None:
        for _ in range(steps):
            if self.attached:
                self.data.qpos[3:6] = self.tcp_pos()
                self.data.qpos[6:10] = [1.0, 0.0, 0.0, 0.0]
                self.data.qvel[3:9] = 0.0
            mujoco.mj_step(self.model, self.data)

    def move(self, target_pos: np.ndarray, steps: int = 30) -> float:
        q_goal = self.solve(target_pos)
        self.data.ctrl[:3] = q_goal
        for _ in range(steps):
            self._physics(1)
            if np.linalg.norm(self.tcp_pos() - target_pos) < 0.004:
                break
        self.data.ctrl[:3] = self.data.qpos[:3]
        return float(np.linalg.norm(self.tcp_pos() - target_pos))

    # -------------------------------------------------------------- 실행
    def run_episode(self, cube_x: float | None = None) -> PickPlaceResult:
        self.ik_iterations = 0
        self.attached = False
        mujoco.mj_resetData(self.model, self.data)
        cube_x = float(self.rng.uniform(0.30, 0.42) if cube_x is None else cube_x)
        cube_y = float(self.rng.uniform(-0.03, 0.03))
        self.data.qpos[3:6] = [cube_x, cube_y, 0.032]
        self.data.qpos[6:10] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[:3] = [0.9, 0.9, 2.0]
        self.data.ctrl[:] = self.data.qpos[:3]
        mujoco.mj_forward(self.model, self.data)
        self._physics(60)

        grasp_height = 0.085
        errors = [
            self.move(np.array([cube_x, cube_y, 0.20]), steps=260),
            self.move(np.array([cube_x, cube_y, 0.14]), steps=200),
            self.move(np.array([cube_x, cube_y, grasp_height]), steps=220),
        ]
        distance_to_cube = float(np.linalg.norm(self.tcp_pos() - self.data.qpos[3:6]))
        grasped = distance_to_cube < 0.065
        if grasped:
            self.attached = True
        errors.append(self.move(np.array([cube_x, cube_y, 0.26]), steps=240))
        errors.append(self.move(np.array([TRAY_CENTER[0], TRAY_CENTER[1], 0.24]), steps=320))
        errors.append(self.move(np.array([TRAY_CENTER[0], TRAY_CENTER[1], 0.10]), steps=260))
        self.attached = False
        self.data.ctrl[:] = self.data.qpos[:3]
        self._physics(150)
        self.move(np.array([0.48, 0.0, 0.28]), steps=200)

        final_cube = self.data.qpos[3:6].copy()
        tray_offset = float(np.linalg.norm(final_cube[:2] - TRAY_CENTER))
        success = grasped and tray_offset < 0.05 and final_cube[2] < 0.09
        return PickPlaceResult(
            success=bool(success),
            final_error_mm=float(max(errors) * 1000.0),
            steps=int(round(self.data.time / self.model.opt.timestep)),
            cube_position=tuple(float(v) for v in final_cube),
            tray_offset_mm=tray_offset * 1000.0,
            ik_iterations=self.ik_iterations,
            grasped=bool(grasped),
        )
