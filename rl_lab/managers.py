"""Isaac Lab의 manager 기반 MDP 구성을 numpy로 옮긴 모듈.

Isaac Lab의 ``ManagerBasedRLEnv``는 관측·보상·행동·종료·이벤트를 각각의 manager가
맡고, 환경은 manager들을 순서대로 호출하기만 합니다. 여기서도 같은 이름과 같은
역할(``ObservationManager``, ``RewardManager``, ``ActionManager``,
``TerminationManager``, ``EventManager``, ``CommandManager``)로 나눠 두어, GPU
워크스테이션의 ``envs/`` 설정과 CPU 검증 코드가 같은 구조를 씁니다.

Isaac Lab과 같이 보상 항목은 ``weight * term * dt``로 더하고, 종료 항목은
``time_out`` 여부를 함께 돌려줍니다. 이벤트는 ``startup``/``reset``/``interval``
세 모드로 나눕니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class ObsTerm:
    func: Callable
    scale: float = 1.0
    noise_std: float = 0.0
    params: dict = field(default_factory=dict)


@dataclass
class ObsGroup:
    terms: dict[str, ObsTerm] = field(default_factory=dict)
    enable_corruption: bool = True
    concatenate: bool = True


class ObservationManager:
    """그룹별로 항목을 모아 하나의 관측 벡터로 잇습니다."""

    def __init__(self, groups: dict[str, ObsGroup]):
        self.groups = groups

    def term_names(self, group: str) -> list[str]:
        return list(self.groups[group].terms)

    def compute(self, env, group: str, rng: np.random.Generator | None = None) -> np.ndarray:
        spec = self.groups[group]
        columns = []
        for name, term in spec.terms.items():
            value = np.asarray(term.func(env, **term.params), dtype=np.float64) * term.scale
            if value.ndim == 1:
                value = value[:, None]
            if spec.enable_corruption and term.noise_std > 0.0 and rng is not None:
                value = value + rng.normal(0.0, term.noise_std, size=value.shape)
            columns.append(value)
        return np.concatenate(columns, axis=1)

    def dim(self, env) -> int:
        return int(self.compute(env, next(iter(self.groups))).shape[1])


@dataclass
class RewardTerm:
    func: Callable
    weight: float = 1.0
    params: dict = field(default_factory=dict)


class RewardManager:
    """보상 항목을 가중치와 dt로 더해 총보상과 항목별 값을 냅니다."""

    def __init__(self, terms: dict[str, RewardTerm], dt: float):
        self.terms = terms
        self.dt = float(dt)

    def compute(self, env) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        total = np.zeros(env.num_envs)
        values: dict[str, np.ndarray] = {}
        for name, term in self.terms.items():
            raw = np.asarray(term.func(env, **term.params), dtype=np.float64)
            weighted = term.weight * raw * self.dt
            values[name] = weighted
            total = total + weighted
        return total, values

    def weights(self) -> dict[str, float]:
        return {name: term.weight for name, term in self.terms.items()}


@dataclass
class TerminationTerm:
    func: Callable
    params: dict = field(default_factory=dict)
    time_out: bool = False


class TerminationManager:
    def __init__(self, terms: dict[str, TerminationTerm]):
        self.terms = terms

    def compute(self, env) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        terminated = np.zeros(env.num_envs, dtype=bool)
        time_out = np.zeros(env.num_envs, dtype=bool)
        detail: dict[str, np.ndarray] = {}
        for name, term in self.terms.items():
            hit = np.asarray(term.func(env, **term.params), dtype=bool)
            detail[name] = hit
            if term.time_out:
                time_out = time_out | hit
            else:
                terminated = terminated | hit
        return terminated, time_out, detail


@dataclass
class EventTerm:
    func: Callable
    mode: str = "reset"  # startup | reset | interval
    params: dict = field(default_factory=dict)
    interval_range_s: tuple[float, float] = (0.0, 0.0)


class EventManager:
    """``startup``은 한 번, ``reset``은 리셋 때, ``interval``은 정해진 간격마다 적용합니다."""

    def __init__(self, terms: dict[str, EventTerm], num_envs: int, rng: np.random.Generator):
        self.terms = terms
        self.rng = rng
        self._next_interval = {
            name: rng.uniform(*term.interval_range_s, size=num_envs)
            for name, term in terms.items()
            if term.mode == "interval"
        }
        self.applied_counts = {name: 0 for name in terms}

    def apply(self, env, mode: str, env_ids: np.ndarray | None = None) -> None:
        ids = np.arange(env.num_envs) if env_ids is None else np.asarray(env_ids)
        if ids.size == 0:
            return
        for name, term in self.terms.items():
            if term.mode != mode:
                continue
            term.func(env, ids, self.rng, **term.params)
            self.applied_counts[name] += int(ids.size)

    def step_intervals(self, env, dt: float) -> None:
        """에피소드 경과가 간격을 넘은 환경에 interval 이벤트를 적용합니다."""
        for name, term in self.terms.items():
            if term.mode != "interval":
                continue
            due = np.where(env.episode_seconds >= self._next_interval[name])[0]
            if due.size:
                term.func(env, due, self.rng, **term.params)
                self.applied_counts[name] += int(due.size)
                self._next_interval[name][due] += self.rng.uniform(
                    *term.interval_range_s, size=due.size
                )


@dataclass
class CommandRange:
    low: float
    high: float


class CommandManager:
    """속도 명령처럼 주기적으로 다시 뽑는 명령을 관리합니다."""

    def __init__(
        self,
        name: str,
        ranges: dict[str, CommandRange],
        num_envs: int,
        rng: np.random.Generator,
        resampling_time_s: float = 4.0,
        standing_probability: float = 0.0,
    ):
        self.name = name
        self.ranges = ranges
        self.rng = rng
        self.resampling_time_s = float(resampling_time_s)
        self.standing_probability = float(standing_probability)
        self.command = np.zeros((num_envs, len(ranges)))
        self._next_resample = np.zeros(num_envs)
        self.keys = list(ranges)

    def sample(self, env_ids: np.ndarray | None = None) -> None:
        ids = np.arange(self.command.shape[0]) if env_ids is None else np.asarray(env_ids)
        for column, key in enumerate(self.keys):
            span = self.ranges[key]
            values = self.rng.uniform(span.low, span.high, size=ids.size)
            if self.standing_probability > 0.0:
                standing = self.rng.random(ids.size) < self.standing_probability
                values = np.where(standing, 0.0, values)
            self.command[ids, column] = values
        self._next_resample[ids] = self.resampling_time_s

    def step(self, dt: float) -> None:
        self._next_resample -= dt
        due = np.where(self._next_resample <= 0.0)[0]
        if due.size:
            self.sample(due)

    def get(self, name: str) -> np.ndarray:
        """명령 이름을 주면 전체 명령을, 축 이름을 주면 그 열을 돌려줍니다."""
        if name == self.name:
            return self.command
        return self.command[:, self.keys.index(name)]


class ActionTerm:
    """행동 항목의 공통 규약. ``process_actions``가 실제 명령을 만듭니다."""

    def __init__(self, name: str, action_dim: int, scale: float = 1.0, offset: float = 0.0):
        self.name = name
        self.action_dim = int(action_dim)
        self.scale = float(scale)
        self.offset = float(offset)
        self.raw_actions = None
        self.processed_actions = None

    def process_actions(self, actions: np.ndarray) -> np.ndarray:
        self.raw_actions = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
        self.processed_actions = self.raw_actions * self.scale + self.offset
        return self.processed_actions

    def reset(self, env_ids: np.ndarray | None = None) -> None:
        if self.raw_actions is not None:
            self.raw_actions[...] = 0.0


class JointPositionAction(ActionTerm):
    """정규화된 행동을 관절 목표각으로 바꾸는 위치 제어 항목."""

    def __init__(self, name: str, default_joint_pos: np.ndarray, scale: float = 0.25):
        super().__init__(name, len(default_joint_pos), scale=scale)
        self.default_joint_pos = np.asarray(default_joint_pos, dtype=np.float64)

    def process_actions(self, actions: np.ndarray) -> np.ndarray:
        processed = super().process_actions(actions)
        return processed + self.default_joint_pos[None, :]


class ActionManager:
    def __init__(self, terms: dict[str, ActionTerm]):
        self.terms = terms

    @property
    def action_dim(self) -> int:
        return int(sum(term.action_dim for term in self.terms.values()))

    def process(self, actions: np.ndarray) -> dict[str, np.ndarray]:
        actions = np.asarray(actions, dtype=np.float64)
        out = {}
        start = 0
        for name, term in self.terms.items():
            chunk = actions[:, start : start + term.action_dim]
            out[name] = term.process_actions(chunk)
            start += term.action_dim
        return out

    def reset(self, env_ids: np.ndarray | None = None) -> None:
        for term in self.terms.values():
            term.reset(env_ids)
