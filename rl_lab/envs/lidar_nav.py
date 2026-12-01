"""바퀴 이동 로봇의 LiDAR 장애물 회피 주행.

Isaac Lab에서는 ``RayCaster``가 로봇 몸체에 붙은 광선 묶음의 거리를 돌려줍니다.
여기서는 MuJoCo의 ``mj_ray``로 같은 일을 합니다. 로봇은 차동 구동(전진 속도와
각속도)으로 움직이고, 관측에는 목표까지의 거리·방위와 9개 구역의 최소 거리가
들어갑니다. 72개 광선을 9개 구역으로 줄여 관측 차원을 낮춘 것이 핵심입니다.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from .. import mathx
from ..managers import RewardManager, RewardTerm
from .base import MujocoVecEnv

MODEL_PATH = str(Path(__file__).resolve().parents[2] / "models" / "lidar_room.xml")
OBSTACLE_GEOMS = ["box_a", "box_b", "box_c", "box_d"]
ROOM_X = 4.6
ROOM_Y = 3.5
CLAMP_X = 4.78
CLAMP_Y = 3.78
GOAL_TOLERANCE = 0.25
ROBOT_RADIUS = 0.13


class LidarNavEnv(MujocoVecEnv):
    model_path = MODEL_PATH
    frame_skip = 1

    def __init__(
        self,
        num_envs: int = 16,
        seed: int = 0,
        max_episode_steps: int = 600,
        num_rays: int = 72,
        num_sectors: int = 9,
        max_range: float = 6.0,
        speed_limit: float = 0.5,
        turn_limit: float = 1.5,
    ):
        super().__init__(num_envs, max_episode_steps, seed)
        self.dt = 0.05
        self.num_rays = int(num_rays)
        self.num_sectors = int(num_sectors)
        self.max_range = float(max_range)
        self.speed_limit = float(speed_limit)
        self.turn_limit = float(turn_limit)
        self.ray_angles = np.linspace(-np.pi, np.pi, self.num_rays, endpoint=False)
        self.sector_angles = np.linspace(-np.pi, np.pi, self.num_sectors, endpoint=False)
        self._sector_index = np.array(
            [
                int(np.argmin(np.abs(mathx.normalize_angle(self.ray_angles - angle))))
                for angle in self.sector_angles
            ]
        )
        self._robot_body = self.body_id("robot")
        self._lidar_site = self.site_id("lidar")
        self.goal = np.zeros((self.num_envs, 2))
        self.pose = np.zeros((self.num_envs, 3))
        self.prev_goal_dist = np.zeros(self.num_envs)
        self.goal_dist = np.zeros(self.num_envs)
        self.range_image = np.zeros((self.num_envs, self.num_rays))
        self.sector_range = np.zeros((self.num_envs, self.num_sectors))
        self.min_range = np.zeros(self.num_envs)
        self.collided = np.zeros(self.num_envs, dtype=bool)
        self.reached = np.zeros(self.num_envs, dtype=bool)
        self._noise_rng = np.random.default_rng(seed + 7)
        self._obstacle_base = {
            name: self.models[0].geom_pos[self.geom_id(name)].copy() for name in OBSTACLE_GEOMS
        }
        self._obstacle_size = {
            name: self.models[0].geom_size[self.geom_id(name)].copy() for name in OBSTACLE_GEOMS
        }
        self.reward_manager = RewardManager(
            {
                "progress": RewardTerm(lambda env: (env.prev_goal_dist - env.goal_dist) / env.dt, weight=1.0),
                "goal": RewardTerm(lambda env: env.reached.astype(np.float64), weight=30.0),
                "collision": RewardTerm(lambda env: env.collided.astype(np.float64), weight=-30.0),
                "close": RewardTerm(lambda env: mathx.exp_kernel(env.goal_dist**2, 1.0), weight=0.5),
            },
            dt=self.dt,
        )
        self._observation_dim = 1 + 2 + self.num_sectors + 1

    @property
    def observation_dim(self) -> int:
        return self._observation_dim

    @property
    def action_dim(self) -> int:
        return 2

    # ------------------------------------------------------------------ 계산
    def goal_bearing(self) -> np.ndarray:
        delta = self.goal - self.pose[:, :2]
        angle = np.arctan2(delta[:, 1], delta[:, 0]) - self.pose[:, 2]
        return np.stack([np.sin(angle), np.cos(angle)], axis=-1)

    def _scan(self, index: int) -> None:
        model, data = self.models[index], self.datas[index]
        origin = data.site_xpos[self._lidar_site] + np.array([0.0, 0.0, 0.05])
        yaw = self.pose[index, 2]
        for ray, angle in enumerate(self.ray_angles):
            direction = np.array([np.cos(yaw + angle), np.sin(yaw + angle), 0.0])
            geom_id = np.zeros(1, dtype=np.int32)
            distance = mujoco.mj_ray(model, data, origin, direction, None, True, self._robot_body, geom_id)
            if distance < 0.0:
                distance = self.max_range
            self.range_image[index, ray] = min(distance, self.max_range)
        self.sector_range[index] = self.range_image[index, self._sector_index]
        self.min_range[index] = float(self.range_image[index].min())

    def _set_pose(self, index: int) -> None:
        data = self.datas[index]
        x, y, yaw = self.pose[index]
        data.qpos[:3] = [x, y, 0.12]
        data.qpos[3:7] = mathx.quat_from_euler_xyz(0.0, 0.0, yaw)
        data.qvel[:] = 0.0
        mujoco.mj_forward(self.models[index], data)
        self._scan(index)
        delta = self.goal[index] - self.pose[index, :2]
        self.goal_dist[index] = float(np.linalg.norm(delta))

    def _clearance(self, index: int, point: np.ndarray) -> float:
        """점에서 장애물 상자까지의 최소 거리(상자 크기 제외)를 잽니다."""
        best = np.inf
        for name in OBSTACLE_GEOMS:
            geom = self.geom_id(name)
            center = self.models[index].geom_pos[geom, :2]
            half = self._obstacle_size[name][:2]
            delta = np.abs(point - center) - half
            distance = float(np.linalg.norm(np.maximum(delta, 0.0)))
            best = min(best, distance)
        return best

    def _free_point(self, index: int, clearance: float = 0.45) -> np.ndarray:
        for _ in range(200):
            candidate = np.array([self.rng.uniform(-ROOM_X, ROOM_X), self.rng.uniform(-ROOM_Y, ROOM_Y)])
            if self._clearance(index, candidate) > clearance:
                return candidate
        return np.zeros(2)

    def _sample_pose(self, index: int) -> None:
        rng = self.rng
        for _ in range(50):
            candidate = self._free_point(index)
            if np.linalg.norm(candidate - self.goal[index]) > 1.2:
                self.pose[index, :2] = candidate
                break
        self.pose[index, 2] = float(
            np.arctan2(*(self.goal[index] - self.pose[index, :2])[::-1]) + rng.uniform(-0.4, 0.4)
        )

    def _randomize_obstacles(self, index: int) -> None:
        """상자 위치를 기준점에서 조금씩 흔들어 매번 다른 배치를 만듭니다."""
        model = self.models[index]
        for name in OBSTACLE_GEOMS:
            geom = self.geom_id(name)
            base = self._obstacle_base[name]
            offset = self.rng.uniform(-0.35, 0.35, size=2)
            model.geom_pos[geom, 0] = np.clip(base[0] + offset[0], -ROOM_X + 0.7, ROOM_X - 0.7)
            model.geom_pos[geom, 1] = np.clip(base[1] + offset[1], -ROOM_Y + 0.7, ROOM_Y - 0.7)
        mujoco.mj_forward(model, self.datas[index])

    # ------------------------------------------------------------------ 루프
    def _reset_env(self, index: int) -> None:
        self._randomize_obstacles(index)
        rng = self.rng
        for _ in range(100):
            goal = self._free_point(index, clearance=0.5)
            if np.linalg.norm(goal) > 2.5:
                self.goal[index] = goal
                break
        self._sample_pose(index)
        self._set_pose(index)
        self.prev_goal_dist[index] = self.goal_dist[index]
        self.collided[index] = False
        self.reached[index] = False
        self.episode_seconds[index] = 0.0

    def _apply_action(self, index: int, action: np.ndarray) -> None:
        action = np.clip(action, -1.0, 1.0)
        speed = action[0] * self.speed_limit
        turn = action[1] * self.turn_limit
        self.pose[index, 2] = mathx.normalize_angle(self.pose[index, 2] + turn * self.dt)
        self.pose[index, 0] += speed * np.cos(self.pose[index, 2]) * self.dt
        self.pose[index, 1] += speed * np.sin(self.pose[index, 2]) * self.dt
        self.pose[index, 0] = np.clip(self.pose[index, 0], -CLAMP_X, CLAMP_X)
        self.pose[index, 1] = np.clip(self.pose[index, 1], -CLAMP_Y, CLAMP_Y)
        self.prev_goal_dist[index] = self.goal_dist[index]
        self._set_pose(index)
        self.episode_seconds[index] += self.dt
        self.collided[index] = self.collided[index] or bool(self.min_range[index] < ROBOT_RADIUS)
        self.reached[index] = bool(self.goal_dist[index] < GOAL_TOLERANCE)

    def _terminated_all(self) -> np.ndarray:
        return self.collided | self.reached

    def _observe_all(self) -> np.ndarray:
        return np.concatenate(
            [
                self.goal_dist[:, None] / 8.0,
                self.goal_bearing(),
                self.sector_range / self.max_range,
                np.zeros((self.num_envs, 1)),
            ],
            axis=1,
        )

    def _metrics(self, index: int) -> dict[str, float]:
        return {
            "success": float(self.reached[index]),
            "collision": float(self.collided[index]),
            "goal_distance": float(self.goal_dist[index]),
            "min_range": float(self.min_range[index]),
        }


class SectorPolicy:
    """구역별 최소 거리와 목표 방위만 보고 속도·각속도를 내는 회피 주행 정책.

    진행이 막히면(목표 거리가 줄지 않으면) 잠시 제자리에서 돌아 빠져나온 뒤 다시
    목표를 향합니다. 이 탈출 동작이 없으면 장애물 사이 오목한 구간에서 멈춰 서는
    경우가 남습니다.
    """

    def __init__(
        self,
        num_sectors: int = 9,
        safe_range: float = 0.9,
        cruise: float = 0.5,
        turn_gain: float = 2.0,
        stuck_patience: int = 40,
        escape_steps: int = 18,
    ):
        self.num_sectors = num_sectors
        self.safe_range = safe_range
        self.cruise = cruise
        self.turn_gain = turn_gain
        self.stuck_patience = stuck_patience
        self.escape_steps = escape_steps
        self.angles = np.linspace(-np.pi, np.pi, num_sectors, endpoint=False)
        self._best = None
        self._stuck = None
        self._escape = None
        self._side = None

    def reset(self) -> None:
        self._best = None
        self._stuck = None
        self._escape = None
        self._side = None

    def act(self, obs: np.ndarray, deterministic: bool = True, rng: np.random.Generator | None = None) -> np.ndarray:
        rows = obs.shape[0]
        if self._best is None or self._best.shape[0] != rows:
            self.reset()
            self._best = np.full(rows, np.inf)
            self._stuck = np.zeros(rows, dtype=int)
            self._side = np.ones(rows)
        distance = obs[:, 0] * 8.0
        bearing = np.arctan2(obs[:, 1], obs[:, 2])
        sectors = obs[:, 3 : 3 + self.num_sectors] * 6.0
        near = sectors[:, np.abs(self.angles) < 2.1].min(axis=1)
        front = sectors[:, np.abs(self.angles) < 1.1].min(axis=1)
        clearance = np.clip((near - 0.35) / self.safe_range, 0.0, 1.0)
        nearest = np.argmin(sectors, axis=1)
        turn_bias = -np.sign(self.angles[nearest]) * (1.0 - clearance) * 1.2
        turn = np.clip(self.turn_gain * (bearing + turn_bias), -1.0, 1.0)
        speed = self.cruise * clearance * np.clip(distance / 0.8, 0.25, 1.0)
        speed = np.where(np.abs(bearing) < 1.0, speed, 0.15 * clearance)
        turn = np.where(front < 0.3, self._side, turn)
        speed = np.where(front < 0.3, 0.0, speed)

        improved = distance < self._best - 0.05
        self._best = np.where(improved, distance, self._best)
        self._stuck = np.where(improved, 0, self._stuck + 1)
        start_escape = self._stuck > self.stuck_patience
        self._side = np.where(start_escape, -self._side, self._side)
        self._stuck = np.where(start_escape, 0, self._stuck)
        return np.stack([speed / self.cruise, turn], axis=-1)
