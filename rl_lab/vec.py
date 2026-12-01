"""여러 환경을 한 번에 굴리는 벡터 환경의 공통 뼈대.

Isaac Lab은 ``num_envs`` 개의 환경을 GPU에서 병렬로 굴립니다. CPU 검증에서는
MuJoCo 장면마다 ``MjData``를 하나씩 두고, 물리 스텝은 환경별로 밟되 관측·보상·종료는
한 번에 배열로 계산합니다. Isaac Lab이 매 스텝 모든 환경의 관측을 한 텐서로 만드는
방식과 같은 순서입니다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class VecEnv(ABC):
    """``reset``/``step``/``evaluate`` 규약을 정한 벡터 환경 기반 클래스."""

    def __init__(self, num_envs: int, max_episode_steps: int, seed: int = 0):
        self.num_envs = int(num_envs)
        self.max_episode_steps = int(max_episode_steps)
        self.rng = np.random.default_rng(seed)
        self.episode_return = np.zeros(self.num_envs)
        self.episode_length = np.zeros(self.num_envs, dtype=np.int64)
        self.completed_returns: list[float] = []
        self.completed_lengths: list[int] = []
        self.last_reward_terms: dict[str, float] = {}
        self._term_accumulator: dict[str, float] = {}
        self._term_count = 0

    # ------------------------------------------------------------------ 규약
    @property
    @abstractmethod
    def observation_dim(self) -> int: ...

    @property
    @abstractmethod
    def action_dim(self) -> int: ...

    @abstractmethod
    def _reset_env(self, index: int) -> None: ...

    @abstractmethod
    def _apply_action(self, index: int, action: np.ndarray) -> None: ...

    @abstractmethod
    def _observe_all(self) -> np.ndarray: ...

    @abstractmethod
    def _reward_all(self) -> tuple[np.ndarray, dict[str, np.ndarray]]: ...

    @abstractmethod
    def _terminated_all(self) -> np.ndarray: ...

    def _after_env_step(self) -> None:
        """모든 환경을 한 번 밟은 뒤 한 번만 할 일(명령 재샘플 등)을 둡니다."""

    def _metrics(self, index: int) -> dict[str, float]:
        return {}

    # ------------------------------------------------------------- 공통 루프
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.episode_return[:] = 0.0
        self.episode_length[:] = 0
        for index in range(self.num_envs):
            self._reset_env(index)
        return self._observe_all()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (self.num_envs, self.action_dim):
            raise ValueError(f"행동 모양이 ({self.num_envs}, {self.action_dim})가 아닙니다: {actions.shape}")
        for index in range(self.num_envs):
            self._apply_action(index, actions[index])
        self._after_env_step()
        rewards, terms = self._reward_all()
        terminated = self._terminated_all()
        self.episode_return += rewards
        self.episode_length += 1
        for name, value in terms.items():
            self._term_accumulator[name] = self._term_accumulator.get(name, 0.0) + float(np.mean(value))
        self._term_count += 1
        dones = terminated.copy()
        timed_out = self.episode_length >= self.max_episode_steps
        for index in range(self.num_envs):
            if timed_out[index]:
                dones[index] = True
            if dones[index]:
                self.completed_returns.append(float(self.episode_return[index]))
                self.completed_lengths.append(int(self.episode_length[index]))
                self._reset_env(index)
                self.episode_return[index] = 0.0
                self.episode_length[index] = 0
        if self._term_count:
            self.last_reward_terms = {k: v / self._term_count for k, v in self._term_accumulator.items()}
            self._term_accumulator.clear()
            self._term_count = 0
        return self._observe_all(), rewards, dones, {"reward_terms": self.last_reward_terms}

    def mean_episode_return(self, window: int = 20) -> float:
        if not self.completed_returns:
            return float("nan")
        return float(np.mean(self.completed_returns[-window:]))

    def mean_episode_length(self, window: int = 20) -> float:
        if not self.completed_lengths:
            return float("nan")
        return float(np.mean(self.completed_lengths[-window:]))

    def evaluate(
        self,
        policy,
        episodes: int = 20,
        deterministic: bool = True,
        seed: int | None = None,
    ) -> dict[str, float]:
        """정책을 여러 에피소드 굴려 성공·복귀·길이를 집계합니다."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        results: list[dict[str, float]] = []
        for _ in range(episodes):
            self._reset_env(0)
            obs = self._observe_all()[0]
            total = 0.0
            steps = 0
            metrics = self._metrics(0)
            for _ in range(self.max_episode_steps):
                action = policy.act(obs[None, :], deterministic=deterministic, rng=self.rng)[0]
                action = np.clip(action, -1.0, 1.0)
                self._apply_action(0, action)
                self._after_env_step()
                reward = float(self._reward_all()[0][0])
                total += reward
                steps += 1
                obs = self._observe_all()[0]
                metrics = self._metrics(0)
                if bool(self._terminated_all()[0]):
                    break
            metrics = dict(metrics)
            metrics.update({"return": total, "length": float(steps)})
            results.append(metrics)
        summary: dict[str, float] = {}
        keys = sorted({key for item in results for key in item})
        for key in keys:
            values = np.array([item.get(key, np.nan) for item in results], dtype=float)
            summary[key] = float(np.nanmean(values))
        return summary
