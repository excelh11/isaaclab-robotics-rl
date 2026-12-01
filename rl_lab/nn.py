"""numpy로 직접 구현한 작은 신경망과 Adam optimizer.

Isaac Lab의 학습은 rsl_rl(PyTorch)이 맡습니다. 이 저장소는 CPU에서 같은 PPO 계산이
실제로 수렴하는지 확인하려고, 은닉층 두 개짜리 MLP와 Adam만 numpy로 옮겨 두었습니다.
역전파는 각 층이 자신의 입력을 기억해 두었다가 다음 층의 기울기를 받아 계산하는
방식이라, ``tests/test_ppo.py``의 수치 미분 검사로 기울기를 직접 대조합니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(np.clip(x, -60.0, 0.0)))


def elu_grad(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, 1.0, y + 1.0)


def tanh_act(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def tanh_grad(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 1.0 - y * y


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def relu_grad(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(x.dtype)


ACTIVATIONS = {
    "elu": (elu, elu_grad),
    "tanh": (tanh_act, tanh_grad),
    "relu": (relu, relu_grad),
}


@dataclass
class MLP:
    """은닉층 크기 목록과 활성화 이름으로 만드는 완전연결 신경망."""

    sizes: list[int]
    activation: str = "elu"
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    out_scale: float = 0.01

    def __post_init__(self) -> None:
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"지원하지 않는 활성화 함수: {self.activation}")
        self.act, self.act_grad = ACTIVATIONS[self.activation]
        self.params: list[np.ndarray] = []
        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:]):
            # PyTorch Linear 기본 초기화와 같은 균등분포 범위를 씁니다.
            bound = 1.0 / np.sqrt(fan_in)
            self.params.append(self.rng.uniform(-bound, bound, size=(fan_in, fan_out)))
            self.params.append(np.zeros(fan_out))
        if self.out_scale != 1.0:
            self.params[-2] *= self.out_scale
        self._cache: list[tuple[np.ndarray, np.ndarray]] = []

    @property
    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params))

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache = []
        h = np.asarray(x, dtype=np.float64)
        n_layers = len(self.params) // 2
        for index in range(n_layers):
            w = self.params[2 * index]
            b = self.params[2 * index + 1]
            z = h @ w + b
            if index < n_layers - 1:
                out = self.act(z)
                self._cache.append((h, z))
                h = out
            else:
                self._cache.append((h, z))
                h = z
        return h

    def backward(self, grad_out: np.ndarray) -> list[np.ndarray]:
        grads = [None] * len(self.params)
        g = np.asarray(grad_out, dtype=np.float64)
        n_layers = len(self.params) // 2
        for index in reversed(range(n_layers)):
            h, z = self._cache[index]
            if index < n_layers - 1:
                g = g * self.act_grad(z, self.act(z))
            grads[2 * index] = h.T @ g
            grads[2 * index + 1] = g.sum(axis=0)
            g = g @ self.params[2 * index].T
        return grads

    def copy_from(self, other: "MLP") -> None:
        for mine, theirs in zip(self.params, other.params):
            mine[...] = theirs

    def state(self) -> dict[str, np.ndarray]:
        out = {}
        for index, value in enumerate(self.params):
            out[f"p{index}"] = value.copy()
        return out

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        for index, value in enumerate(self.params):
            value[...] = state[f"p{index}"]


class Adam:
    """편향 보정을 포함한 Adam. 학습률은 바깥에서 바꿀 수 있습니다."""

    def __init__(self, params: list[np.ndarray], lr: float = 1.0e-3, betas=(0.9, 0.999), eps: float = 1.0e-8):
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray]) -> None:
        if len(grads) != len(self.params):
            raise ValueError("기울기 개수와 파라미터 개수가 다릅니다")
        self.t += 1
        bias1 = 1.0 - self.beta1**self.t
        bias2 = 1.0 - self.beta2**self.t
        for param, grad, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.beta1
            m += (1.0 - self.beta1) * grad
            v *= self.beta2
            v += (1.0 - self.beta2) * grad * grad
            m_hat = m / bias1
            v_hat = v / bias2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def state(self) -> dict[str, np.ndarray]:
        out = {"adam_t": np.array(self.t)}
        for index, (m, v) in enumerate(zip(self.m, self.v)):
            out[f"m{index}"] = m.copy()
            out[f"v{index}"] = v.copy()
        return out

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        self.t = int(state["adam_t"])
        for index, (m, v) in enumerate(zip(self.m, self.v)):
            m[...] = state[f"m{index}"]
            v[...] = state[f"v{index}"]
