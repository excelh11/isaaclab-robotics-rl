"""도메인 랜덤화(domain randomization) 표본 뽑기.

Isaac Lab의 이벤트 항목 이름을 그대로 씁니다. ``mode="startup"``은 모델을 만들 때
한 번, ``mode="reset"``은 에피소드마다, ``mode="interval"``은 정해진 간격마다
적용합니다. 학습이 진행되면서 난이도를 올릴 때는 ``scale``을 0에서 1로 키워
랜덤화 폭을 넓힙니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RandomizationRange:
    low: float
    high: float

    def scaled(self, scale: float) -> tuple[float, float]:
        """중심은 그대로 두고 폭만 ``scale``배로 줄입니다."""
        center = 0.5 * (self.low + self.high)
        half = 0.5 * (self.high - self.low) * float(np.clip(scale, 0.0, 1.0))
        return center - half, center + half


@dataclass
class DomainRandomizationCfg:
    mass_scale: RandomizationRange = field(default_factory=lambda: RandomizationRange(0.8, 1.25))
    ground_friction: RandomizationRange = field(default_factory=lambda: RandomizationRange(0.6, 1.2))
    joint_offset: RandomizationRange = field(default_factory=lambda: RandomizationRange(-0.05, 0.05))
    reset_yaw: RandomizationRange = field(default_factory=lambda: RandomizationRange(-3.14, 3.14))
    push_velocity: RandomizationRange = field(default_factory=lambda: RandomizationRange(0.2, 0.8))
    push_interval_s: RandomizationRange = field(default_factory=lambda: RandomizationRange(0.8, 2.0))
    scale: float = 1.0

    def sample(self, rng: np.random.Generator, size: int = 1) -> dict[str, np.ndarray]:
        scale = self.scale

        def draw(name: RandomizationRange) -> np.ndarray:
            low, high = name.scaled(scale)
            return rng.uniform(low, high, size=size)

        return {
            "mass_scale": draw(self.mass_scale),
            "ground_friction": draw(self.ground_friction),
            "joint_offset": draw(self.joint_offset),
            "reset_yaw": draw(self.reset_yaw),
            "push_velocity": draw(self.push_velocity),
            "push_direction": rng.uniform(0.0, 2.0 * np.pi, size=size),
            "push_interval_s": rng.uniform(self.push_interval_s.low, self.push_interval_s.high, size=size),
        }

    def describe(self) -> dict[str, tuple[float, float]]:
        return {
            "mass_scale": self.mass_scale.scaled(self.scale),
            "ground_friction": self.ground_friction.scaled(self.scale),
            "joint_offset": self.joint_offset.scaled(self.scale),
            "reset_yaw": self.reset_yaw.scaled(self.scale),
            "push_velocity": self.push_velocity.scaled(self.scale),
        }


class RandomizationCurriculum:
    """학습 회차에 따라 랜덤화 폭을 넓히는 스케줄."""

    def __init__(self, cfg: DomainRandomizationCfg, start_iteration: int = 20, full_iteration: int = 120):
        self.cfg = cfg
        self.start_iteration = start_iteration
        self.full_iteration = full_iteration
        cfg.scale = 0.0

    def update(self, iteration: int) -> float:
        span = max(self.full_iteration - self.start_iteration, 1)
        progress = (iteration - self.start_iteration) / span
        self.cfg.scale = float(np.clip(progress, 0.0, 1.0))
        return self.cfg.scale
