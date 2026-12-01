"""MuJoCo 장면을 여러 벌 굴리는 벡터 환경 기반 클래스.

환경마다 ``MjModel``과 ``MjData``를 따로 두기 때문에, 질량·마찰 같은 모델 값을
환경별로 다르게 바꿀 수 있습니다(도메인 랜덤화). 접촉 센서와 레이 캐스터도
이 클래스가 맡아, Isaac Lab의 ``ContactSensor``·``RayCaster``가 돌려주는 값과 같은
형태(몸체별 접촉력, 각도별 거리)로 노출합니다.
"""

from __future__ import annotations

import numpy as np
import mujoco

from ..vec import VecEnv


class MujocoVecEnv(VecEnv):
    model_path: str = ""
    frame_skip: int = 4
    tracked_bodies: tuple[str, ...] = ()
    root_body_name: str = ""
    share_model: bool = False

    def __init__(self, num_envs: int, max_episode_steps: int, seed: int = 0, frame_skip: int | None = None):
        super().__init__(num_envs, max_episode_steps, seed)
        if frame_skip is not None:
            self.frame_skip = frame_skip
        self.models: list[mujoco.MjModel] = []
        self.datas: list[mujoco.MjData] = []
        if self.share_model:
            shared = mujoco.MjModel.from_xml_path(self.model_path)
            self.models = [shared] * self.num_envs
            self.datas = [mujoco.MjData(shared) for _ in range(self.num_envs)]
        else:
            for _ in range(self.num_envs):
                model = mujoco.MjModel.from_xml_path(self.model_path)
                self.models.append(model)
                self.datas.append(mujoco.MjData(model))
        self.dt = float(self.models[0].opt.timestep) * self.frame_skip
        self.num_joints = 0
        self.default_joint_pos = np.zeros(0)
        self.soft_joint_pos_limits = np.zeros((0, 2))
        self.joint_pos = np.zeros((self.num_envs, 0))
        self.joint_vel = np.zeros((self.num_envs, 0))
        self.base_pos_w = np.zeros((self.num_envs, 3))
        self.base_quat_w = np.zeros((self.num_envs, 4))
        self.base_quat_w[:, 0] = 1.0
        self.base_lin_vel_w = np.zeros((self.num_envs, 3))
        self.base_ang_vel_w = np.zeros((self.num_envs, 3))
        self.last_action = np.zeros((self.num_envs, self.action_dim))
        self.prev_action = np.zeros((self.num_envs, self.action_dim))
        self.applied_torque = np.zeros((self.num_envs, 0))
        self.episode_seconds = np.zeros(self.num_envs)
        self.terminated_this_step = np.zeros(self.num_envs, dtype=bool)
        self.phase = np.zeros((self.num_envs, 2))
        self.distance_from_spawn = np.zeros(self.num_envs)
        self.spawn_position = np.zeros((self.num_envs, 3))
        self._air_time = {name: np.zeros(self.num_envs) for name in self.tracked_bodies}
        self._contact_force = {name: np.zeros((self.num_envs, 3)) for name in self.tracked_bodies}
        self._body_vel = {name: np.zeros((self.num_envs, 3)) for name in self.tracked_bodies}
        self.geom_friction_scale = np.ones((self.num_envs, 1))
        self._body_geom_cache = {name: self._body_geoms(self.models[0], self.body_id(name)) for name in self.tracked_bodies}

    # -------------------------------------------------------------- 공통 유틸
    def body_id(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.models[0], mujoco.mjtObj.mjOBJ_BODY, name))

    def site_id(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.models[0], mujoco.mjtObj.mjOBJ_SITE, name))

    def geom_id(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.models[0], mujoco.mjtObj.mjOBJ_GEOM, name))

    def contact_force(self, body_name: str) -> np.ndarray:
        return self._contact_force[body_name]

    def contact_air_time(self, body_name: str) -> np.ndarray:
        return self._air_time[body_name]

    def body_lin_vel(self, body_name: str) -> np.ndarray:
        return self._body_vel[body_name]

    def set_root_state(self, env_ids: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> None:
        for env_id, position, orientation in zip(np.atleast_1d(env_ids), pos, quat):
            data = self.datas[int(env_id)]
            data.qpos[:3] = position
            data.qpos[3:7] = orientation
            data.qvel[:6] = 0.0
            self.base_pos_w[env_id] = position
            self.base_quat_w[env_id] = orientation
            mujoco.mj_forward(self.models[int(env_id)], data)

    def add_root_velocity(self, env_ids: np.ndarray, lin: np.ndarray | None = None, ang: np.ndarray | None = None) -> None:
        for row, env_id in enumerate(np.atleast_1d(env_ids)):
            data = self.datas[int(env_id)]
            if lin is not None:
                data.qvel[:3] += lin[row]
                self.base_lin_vel_w[env_id] = data.qvel[:3]
            if ang is not None:
                data.qvel[3:6] += ang[row]
                self.base_ang_vel_w[env_id] = data.qvel[3:6]

    def set_root_velocity(self, env_ids: np.ndarray, lin: np.ndarray | None = None, ang: np.ndarray | None = None) -> None:
        for row, env_id in enumerate(np.atleast_1d(env_ids)):
            data = self.datas[int(env_id)]
            if lin is not None:
                data.qvel[:3] = lin[row]
                self.base_lin_vel_w[env_id] = lin[row]
            if ang is not None:
                data.qvel[3:6] = ang[row]
                self.base_ang_vel_w[env_id] = ang[row]

    def set_joint_state(self, env_ids: np.ndarray, joint_pos: np.ndarray, joint_vel: np.ndarray) -> None:
        offset = 7 if self.models[0].jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE else 0
        vel_offset = 6 if self.models[0].jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE else 0
        for row, env_id in enumerate(np.atleast_1d(env_ids)):
            data = self.datas[int(env_id)]
            data.qpos[offset : offset + self.num_joints] = joint_pos[row]
            data.qvel[vel_offset : vel_offset + self.num_joints] = joint_vel[row]
            self.joint_pos[env_id] = joint_pos[row]
            self.joint_vel[env_id] = joint_vel[row]

    def set_ground_friction(self, value: float) -> None:
        for model in self.models:
            model.geom_friction[:, 0] = value

    def _advance(self, index: int) -> None:
        model, data = self.models[index], self.datas[index]
        for _ in range(self.frame_skip):
            mujoco.mj_step(model, data)
        self._read_sensors(index)

    def _read_sensors(self, index: int) -> None:
        model, data = self.models[index], self.datas[index]
        if self.tracked_bodies:
            forces = {name: np.zeros(3) for name in self.tracked_bodies}
            ids = {name: self.body_id(name) for name in self.tracked_bodies}
            for contact_id, contact in enumerate(data.contact[: data.ncon]):
                for name in self.tracked_bodies:
                    geoms = self._body_geom_cache[name]
                    if contact.geom1 in geoms or contact.geom2 in geoms:
                        result = np.zeros(6)
                        mujoco.mj_contactForce(model, data, contact_id, result)
                        forces[name] += abs(result[0]) * np.array(contact.frame[:3])
            for name in self.tracked_bodies:
                magnitude = float(np.linalg.norm(forces[name]))
                self._contact_force[name][index] = forces[name]
                if magnitude > 1.0:
                    self._air_time[name][index] = 0.0
                else:
                    self._air_time[name][index] += self.dt
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, ids[name], velocity, 0)
                self._body_vel[name][index] = velocity[3:]

    @staticmethod
    def _body_geoms(model: mujoco.MjModel, body_id: int) -> set[int]:
        return {index for index in range(model.ngeom) if model.geom_bodyid[index] == body_id}

    def _sync_base(self, index: int) -> None:
        model, data = self.models[index], self.datas[index]
        if model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
            self.base_pos_w[index] = data.qpos[:3]
            self.base_quat_w[index] = data.qpos[3:7]
            self.base_lin_vel_w[index] = data.qvel[:3]
            self.base_ang_vel_w[index] = data.qvel[3:6]
            return
        body = self.body_id(self.root_body_name) if self.root_body_name else 1
        self.base_pos_w[index] = data.xpos[body]
        self.base_quat_w[index] = data.xquat[body]
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        self.base_ang_vel_w[index] = velocity[:3]
        self.base_lin_vel_w[index] = velocity[3:]

    def _sync_joints(self, index: int) -> None:
        model, data = self.models[index], self.datas[index]
        offset = 7 if model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE else 0
        vel_offset = 6 if model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE else 0
        self.joint_pos[index] = data.qpos[offset : offset + self.num_joints]
        self.joint_vel[index] = data.qvel[vel_offset : vel_offset + self.num_joints]
        self.applied_torque[index] = data.actuator_force[: model.nu]

    def _observe_all(self) -> np.ndarray:
        return self.observation_manager.compute(self, "policy", self._noise_rng)

    def _reward_all(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        return self.reward_manager.compute(self)

    def _terminated_all(self) -> np.ndarray:
        terminated, _time_out, _detail = self.termination_manager.compute(self)
        self.terminated_this_step = terminated
        return terminated
