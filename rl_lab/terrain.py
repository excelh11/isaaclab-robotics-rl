"""지형 생성과 지형 난이도 커리큘럼.

Isaac Lab은 ``TerrainGenerator``로 평지·경사·요철 지형을 격자로 만들고,
``TerrainImporter``가 그 격자의 원점을 환경 원점으로 옮긴 뒤, 학습이 진행되면
``update_terrain_levels(move_up, move_down)``로 환경을 더 어렵거나 더 쉬운 지형으로
보냅니다. 이 모듈은 같은 필드 이름과 같은 동작을 numpy로 옮겨, CPU에서도 지형
높이장과 난이도 이동 규칙을 수치로 확인할 수 있게 합니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SubTerrainCfg:
    kind: str = "flat"  # flat | pyramid_slope | random_rough | pyramid_stairs
    max_height: float = 0.0
    max_slope_deg: float = 0.0
    step_height: float = 0.0
    step_width: float = 0.3


@dataclass
class TerrainGeneratorCfg:
    seed: int | None = 7
    curriculum: bool = True
    size: tuple[float, float] = (8.0, 8.0)
    border_width: float = 0.0
    num_rows: int = 10
    num_cols: int = 10
    horizontal_scale: float = 0.1
    vertical_scale: float = 0.005
    slope_threshold: float = 0.75
    difficulty_range: tuple[float, float] = (0.0, 1.0)
    sub_terrains: dict[str, SubTerrainCfg] = field(default_factory=dict)


@dataclass
class TerrainGrid:
    heights: np.ndarray
    origins: np.ndarray
    metrics: list[dict[str, float]]
    cfg: TerrainGeneratorCfg

    @property
    def cell_size(self) -> tuple[float, float]:
        return self.cfg.size

    def height_at(self, x: float, y: float) -> float:
        """격자 위 (x, y) 높이를 이중선형 보간으로 읽습니다."""
        cell_h = int(round(self.cfg.size[1] / self.cfg.horizontal_scale))
        cell_w = int(round(self.cfg.size[0] / self.cfg.horizontal_scale))
        width = self.heights.shape[1]
        col = np.clip(x / self.cfg.horizontal_scale, 0, width - 1)
        row = np.clip(y / self.cfg.horizontal_scale, 0, self.heights.shape[0] - 1)
        r0, c0 = int(np.floor(row)), int(np.floor(col))
        r1, c1 = min(r0 + 1, self.heights.shape[0] - 1), min(c0 + 1, width - 1)
        fr, fc = row - r0, col - c0
        top = self.heights[r0, c0] * (1 - fc) + self.heights[r0, c1] * fc
        bottom = self.heights[r1, c0] * (1 - fc) + self.heights[r1, c1] * fc
        value = top * (1 - fr) + bottom * fr
        return float(np.clip(value, 0.0, cell_h * 0.0 + 10.0))


class TerrainGenerator:
    def __init__(self, cfg: TerrainGeneratorCfg):
        self.cfg = cfg
        if not cfg.sub_terrains:
            raise ValueError("sub_terrains가 비어 있습니다")
        self.rng = np.random.default_rng(cfg.seed)

    def difficulty(self, row: int) -> float:
        low, high = self.cfg.difficulty_range
        if self.cfg.num_rows == 1:
            return high
        return float(low + (high - low) * row / (self.cfg.num_rows - 1))

    def generate(self) -> TerrainGrid:
        cfg = self.cfg
        names = list(cfg.sub_terrains)
        cell_h = int(round(cfg.size[1] / cfg.horizontal_scale))
        cell_w = int(round(cfg.size[0] / cfg.horizontal_scale))
        heights = np.zeros((cfg.num_rows * cell_h, cfg.num_cols * cell_w))
        origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))
        metrics: list[dict[str, float]] = []
        for row in range(cfg.num_rows):
            difficulty = self.difficulty(row)
            for col in range(cfg.num_cols):
                name = names[(row * cfg.num_cols + col) % len(names)] if not cfg.curriculum else names[
                    (col + row) % len(names)
                ]
                sub = cfg.sub_terrains[name]
                patch = self._make_patch(sub, difficulty, cell_h, cell_w)
                heights[row * cell_h : (row + 1) * cell_h, col * cell_w : (col + 1) * cell_w] = patch
                origins[row, col] = [col * cfg.size[0], row * cfg.size[1], float(patch.max())]
                metrics.append(self._measure(patch, sub, difficulty))
        return TerrainGrid(heights=heights, origins=origins, metrics=metrics, cfg=cfg)

    def _make_patch(self, sub: SubTerrainCfg, difficulty: float, cell_h: int, cell_w: int) -> np.ndarray:
        cfg = self.cfg
        xs = np.linspace(0.0, cfg.size[0], cell_w, endpoint=False)
        ys = np.linspace(0.0, cfg.size[1], cell_h, endpoint=False)
        xx, yy = np.meshgrid(xs, ys)
        if sub.kind == "flat":
            return np.zeros((cell_h, cell_w))
        if sub.kind == "pyramid_slope":
            slope = np.deg2rad(sub.max_slope_deg * difficulty)
            height = np.tan(slope) * xx
            return np.clip(height, 0.0, sub.max_height)
        if sub.kind == "random_rough":
            amplitude = sub.max_height * difficulty
            noise = self.rng.uniform(-1.0, 1.0, size=(cell_h, cell_w))
            kernel = np.ones(5) / 5.0
            smooth = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, noise)
            smooth = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, smooth)
            return np.clip(amplitude * smooth, -sub.max_height, sub.max_height)
        if sub.kind == "pyramid_stairs":
            step = max(sub.step_width, cfg.horizontal_scale)
            level = np.floor(xx / step)
            return np.clip(level * sub.step_height * difficulty, 0.0, sub.max_height)
        raise ValueError(f"지원하지 않는 지형 종류: {sub.kind}")

    def _measure(self, patch: np.ndarray, sub: SubTerrainCfg, difficulty: float) -> dict[str, float]:
        grad_y, grad_x = np.gradient(patch, self.cfg.horizontal_scale)
        slope_deg = np.degrees(np.arctan(np.hypot(grad_x, grad_y)))
        rough = float(np.std(patch))
        return {
            "difficulty": float(difficulty),
            "kind": sub.kind,
            "max_height": float(patch.max()),
            "min_height": float(patch.min()),
            "mean_slope_deg": float(slope_deg.mean()),
            "max_slope_deg": float(slope_deg.max()),
            "roughness_std": rough,
        }


class TerrainImporter:
    """지형 격자의 원점을 환경 원점으로 옮기고 난이도 이동을 관리합니다."""

    def __init__(self, grid: TerrainGrid, num_envs: int, rng: np.random.Generator, max_init_level: int | None = None):
        self.grid = grid
        self.num_envs = int(num_envs)
        self.rng = rng
        self.num_rows, self.num_cols, _ = grid.origins.shape
        self.terrain_levels = np.zeros(self.num_envs, dtype=np.int64)
        self.terrain_types = np.zeros(self.num_envs, dtype=np.int64)
        self.env_origins = np.zeros((self.num_envs, 3))
        max_level = self.num_rows - 1 if max_init_level is None else int(max_init_level)
        self._max_init_level = int(np.clip(max_level, 0, self.num_rows - 1))
        self.configure_env_origins()

    def configure_env_origins(self, origins: np.ndarray | None = None) -> None:
        if origins is not None:
            self.env_origins = np.asarray(origins, dtype=np.float64).copy()
            return
        self.terrain_levels = self.rng.integers(0, self._max_init_level + 1, size=self.num_envs)
        self.terrain_types = self.rng.integers(0, self.num_cols, size=self.num_envs)
        for env_id in range(self.num_envs):
            row, col = int(self.terrain_levels[env_id]), int(self.terrain_types[env_id])
            self.env_origins[env_id] = self.grid.origins[row, col]

    def update_terrain_levels(self, env_ids: np.ndarray, move_up: np.ndarray, move_down: np.ndarray) -> None:
        for env_id, up, down in zip(np.asarray(env_ids), np.asarray(move_up), np.asarray(move_down)):
            level = int(self.terrain_levels[env_id])
            if up:
                level = min(level + 1, self.num_rows - 1)
            if down:
                level = max(level - 1, 0)
            self.terrain_levels[env_id] = level
            self.env_origins[env_id] = self.grid.origins[level, int(self.terrain_types[env_id])]

    def spawn_height(self, env_id: int) -> float:
        row, col = int(self.terrain_levels[env_id]), int(self.terrain_types[env_id])
        return float(self.grid.origins[row, col, 2])


def terrain_levels_vel(env, command_name: str, max_distance: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """로봇이 지형 한 칸의 절반 이상을 이동했으면 난이도를 올리고, 못 가면 내립니다."""
    distance = env.distance_from_spawn
    move_up = distance > max_distance
    move_down = (distance < max_distance * 0.5) & ~move_up
    return move_up, move_down
