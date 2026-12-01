"""rsl_rl의 PPO 설정 이름을 그대로 따른 numpy PPO.

Isaac Lab에서 정책을 학습할 때 쓰는 ``RslRlOnPolicyRunnerCfg`` /
``RslRlPpoAlgorithmCfg``의 항목 이름(gamma, lam, clip_param, num_learning_epochs,
num_mini_batches, entropy_coef, desired_kl, value_loss_coef, use_clipped_value_loss,
max_grad_norm, schedule)을 그대로 씁니다. 그래서 GPU 워크스테이션에서 쓰는 하이퍼
파라미터와 CPU 검증에서 쓰는 값이 같은 이름으로 비교됩니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from .nn import Adam, MLP

LOG2PI = float(np.log(2.0 * np.pi))


@dataclass
class PPOConfig:
    """PPO 하이퍼파라미터. 이름과 기본값은 rsl_rl 구성을 따릅니다."""

    num_steps_per_env: int = 24
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    clip_param: float = 0.2
    entropy_coef: float = 0.005
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    max_grad_norm: float = 1.0
    learning_rate: float = 1.0e-3
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.01
    init_noise_std: float = 1.0
    actor_hidden_dims: tuple[int, ...] = (64, 64)
    critic_hidden_dims: tuple[int, ...] = (64, 64)
    activation: str = "elu"
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


class GaussianPolicy:
    """평균은 MLP가 내고, 표준편차는 상태와 무관한 학습 파라미터입니다."""

    def __init__(self, obs_dim: int, action_dim: int, cfg: PPOConfig, rng: np.random.Generator):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.cfg = cfg
        self.actor = MLP([obs_dim, *cfg.actor_hidden_dims, action_dim], cfg.activation, rng, out_scale=0.01)
        self.log_std = np.full(action_dim, float(np.log(cfg.init_noise_std)))
        self.optimizer = Adam([*self.actor.params, self.log_std], lr=cfg.learning_rate)
        self._params_count = len(self.actor.params)

    @property
    def num_parameters(self) -> int:
        return self.actor.num_parameters + self.action_dim

    @property
    def std(self) -> np.ndarray:
        return np.exp(self.log_std)

    def mean(self, obs: np.ndarray) -> np.ndarray:
        return self.actor.forward(obs)

    def act(self, obs: np.ndarray, deterministic: bool = False, rng: np.random.Generator | None = None) -> np.ndarray:
        mu = self.mean(obs)
        if deterministic:
            return mu
        if rng is None:
            raise ValueError("확률적 행동에는 난수 생성기가 필요합니다")
        return mu + self.std * rng.standard_normal(mu.shape)

    def log_prob(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        mu = self.mean(obs)
        var = self.std**2
        return -0.5 * np.sum((actions - mu) ** 2 / var, axis=-1) - np.sum(self.log_std) - 0.5 * self.action_dim * LOG2PI

    def entropy(self) -> float:
        return float(np.sum(self.log_std) + 0.5 * self.action_dim * (1.0 + LOG2PI))

    def loss_and_grads(self, obs, actions, old_logp, advantages) -> tuple[float, list[np.ndarray]]:
        """PPO clipped surrogate의 손실과 파라미터 기울기를 함께 돌려줍니다."""
        batch = obs.shape[0]
        mu = self.actor.forward(obs)
        var = self.std**2
        logp = -0.5 * np.sum((actions - mu) ** 2 / var, axis=-1) - np.sum(self.log_std) - 0.5 * self.action_dim * LOG2PI
        log_ratio = np.clip(logp - old_logp, -20.0, 20.0)
        ratio = np.exp(log_ratio)
        surr1 = ratio * advantages
        surr2 = np.clip(ratio, 1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param) * advantages
        take_unclipped = surr1 <= surr2
        loss = -float(np.mean(np.minimum(surr1, surr2))) - self.cfg.entropy_coef * self.entropy()
        d_logp = np.where(take_unclipped, -advantages * ratio / batch, 0.0)
        d_mu = d_logp[:, None] * (actions - mu) / var
        grads = self.actor.backward(d_mu)
        # 표준편차는 평균과 함께 학습되는 파라미터이므로 두 항의 기울기를 모두 넣습니다.
        d_log_std = np.sum(d_logp[:, None] * (((actions - mu) ** 2) / var - 1.0), axis=0)
        d_log_std = d_log_std - self.cfg.entropy_coef
        grads.append(d_log_std)
        return loss, grads

    def state(self) -> dict[str, np.ndarray]:
        out = self.actor.state()
        out["log_std"] = self.log_std.copy()
        return out

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        self.actor.load_state(state)
        self.log_std[...] = state["log_std"]


class ValueFunction:
    def __init__(self, obs_dim: int, cfg: PPOConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.critic = MLP([obs_dim, *cfg.critic_hidden_dims, 1], cfg.activation, rng)
        self.optimizer = Adam(self.critic.params, lr=cfg.learning_rate)

    def predict(self, obs: np.ndarray) -> np.ndarray:
        return self.critic.forward(obs)[:, 0]

    def loss_and_grads(self, obs, returns, old_values) -> tuple[float, list[np.ndarray]]:
        values = self.critic.forward(obs)[:, 0]
        target = returns
        loss_unclipped = np.square(values - target)
        if self.cfg.use_clipped_value_loss:
            clipped = old_values + np.clip(values - old_values, -self.cfg.clip_param, self.cfg.clip_param)
            loss_clipped = np.square(clipped - target)
            use_clipped = loss_clipped > loss_unclipped
            loss = 0.5 * self.cfg.value_loss_coef * float(np.mean(np.maximum(loss_unclipped, loss_clipped)))
            grad = np.where(use_clipped, 0.0, values - target) * self.cfg.value_loss_coef / values.shape[0]
        else:
            loss = 0.5 * self.cfg.value_loss_coef * float(np.mean(loss_unclipped))
            grad = (values - target) * self.cfg.value_loss_coef / values.shape[0]
        grads = self.critic.backward(grad[:, None])
        return loss, grads

    def state(self) -> dict[str, np.ndarray]:
        return self.critic.state()

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        self.critic.load_state(state)


def clip_gradients(grads: list[np.ndarray], max_norm: float) -> list[np.ndarray]:
    total = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
    if total > max_norm and total > 0.0:
        scale = max_norm / (total + 1e-12)
        return [g * scale for g in grads]
    return grads


@dataclass
class Rollout:
    obs: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    logp: list[np.ndarray] = field(default_factory=list)
    values: list[np.ndarray] = field(default_factory=list)
    rewards: list[np.ndarray] = field(default_factory=list)
    dones: list[np.ndarray] = field(default_factory=list)

    def clear(self) -> None:
        for item in (self.obs, self.actions, self.logp, self.values, self.rewards, self.dones):
            item.clear()

    def stacked(self) -> dict[str, np.ndarray]:
        def cat(name: str, extra_dims: int = 0) -> np.ndarray:
            arrays = getattr(self, name)
            data = np.stack(arrays, axis=1)  # (N, T, ...)
            return data.reshape((-1, *data.shape[2:]))

        return {
            "obs": cat("obs"),
            "actions": cat("actions"),
            "logp": cat("logp"),
            "values": cat("values"),
            "rewards": cat("rewards"),
            "dones": cat("dones"),
        }


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """일반화 이점 추정(GAE). 배열 모양은 (N, T)입니다."""
    num_envs, horizon = rewards.shape
    advantages = np.zeros((num_envs, horizon), dtype=np.float64)
    running = np.zeros(num_envs, dtype=np.float64)
    for step in reversed(range(horizon)):
        next_value = last_values if step == horizon - 1 else values[:, step + 1]
        next_done = dones[:, step].astype(np.float64)
        delta = rewards[:, step] + gamma * next_value * (1.0 - next_done) - values[:, step]
        running = delta + gamma * lam * (1.0 - next_done) * running
        advantages[:, step] = running
    returns = advantages + values
    return advantages, returns


class PPO:
    """rsl_rl의 OnPolicyRunner가 하는 일을 옮긴 학습기."""

    def __init__(self, obs_dim: int, action_dim: int, cfg: PPOConfig | None = None, seed: int = 42):
        self.cfg = cfg or PPOConfig()
        self.rng = np.random.default_rng(seed)
        self.policy = GaussianPolicy(obs_dim, action_dim, self.cfg, self.rng)
        self.value = ValueFunction(obs_dim, self.cfg, self.rng)
        self.learning_rate = self.cfg.learning_rate
        self.last_kl = 0.0

    @property
    def num_parameters(self) -> int:
        return self.policy.num_parameters + self.value.critic.num_parameters

    def evaluate(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.value.predict(obs), self.policy.log_prob(obs, self.policy.mean(obs))

    def update(self, batch: dict[str, np.ndarray], last_values: np.ndarray) -> dict[str, float]:
        rewards = batch["rewards"].reshape(-1, self.cfg.num_steps_per_env)
        values = batch["values"].reshape(-1, self.cfg.num_steps_per_env)
        dones = batch["dones"].reshape(-1, self.cfg.num_steps_per_env)
        advantages, returns = compute_gae(rewards, values, dones, last_values, self.cfg.gamma, self.cfg.lam)
        advantages_flat = advantages.reshape(-1)
        returns_flat = returns.reshape(-1)
        advantages_flat = (advantages_flat - advantages_flat.mean()) / (advantages_flat.std() + 1e-8)

        obs = batch["obs"]
        actions = batch["actions"]
        old_logp = batch["logp"]
        old_values = batch["values"]
        sample_count = obs.shape[0]
        batch_size = max(1, sample_count // self.cfg.num_mini_batches)

        losses = {"policy": 0.0, "value": 0.0, "kl": 0.0, "entropy": 0.0}
        rounds = 0
        for _ in range(self.cfg.num_learning_epochs):
            order = self.rng.permutation(sample_count)
            for start in range(0, sample_count, batch_size):
                index = order[start : start + batch_size]
                if index.size < 2:
                    continue
                loss_pi, grads_pi = self.policy.loss_and_grads(
                    obs[index], actions[index], old_logp[index], advantages_flat[index]
                )
                self.policy.optimizer.step(clip_gradients(grads_pi, self.cfg.max_grad_norm))
                self.policy.log_std[...] = np.clip(self.policy.log_std, np.log(0.02), np.log(1.5))
                loss_v, grads_v = self.value.loss_and_grads(obs[index], returns_flat[index], old_values[index])
                self.value.optimizer.step(clip_gradients(grads_v, self.cfg.max_grad_norm))
                new_logp = self.policy.log_prob(obs[index], actions[index])
                losses["policy"] += loss_pi
                losses["value"] += loss_v
                losses["kl"] += float(np.mean(old_logp[index] - new_logp))
                losses["entropy"] += self.policy.entropy()
                rounds += 1

        rounds = max(rounds, 1)
        self.last_kl = losses["kl"] / rounds
        if self.cfg.schedule == "adaptive":
            if self.last_kl > 2.0 * self.cfg.desired_kl:
                self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
            elif self.last_kl < 0.5 * self.cfg.desired_kl:
                self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
            self.policy.optimizer.lr = self.learning_rate
            self.value.optimizer.lr = self.learning_rate
        return {
            "policy_loss": losses["policy"] / rounds,
            "value_loss": losses["value"] / rounds,
            "kl": self.last_kl,
            "entropy": losses["entropy"] / rounds,
            "learning_rate": self.learning_rate,
        }

    def save(self, path) -> None:
        state = {"config": np.array([str(self.cfg.to_dict())])}
        state.update({f"policy/{k}": v for k, v in self.policy.state().items()})
        state.update({f"value/{k}": v for k, v in self.value.state().items()})
        np.savez_compressed(path, **state)

    def load(self, path) -> None:
        data = np.load(path, allow_pickle=False)
        policy_state = {k.split("/", 1)[1]: data[k] for k in data.files if k.startswith("policy/")}
        value_state = {k.split("/", 1)[1]: data[k] for k in data.files if k.startswith("value/")}
        self.policy.load_state(policy_state)
        self.value.load_state(value_state)


class Runner:
    """rollout 수집과 PPO 갱신을 반복하는 학습 루프."""

    def __init__(self, env, cfg: PPOConfig, seed: int = 42, log_every: int = 10):
        self.env = env
        self.cfg = cfg
        self.log_every = log_every
        self.ppo = PPO(env.observation_dim, env.action_dim, cfg, seed)
        self.rollout = Rollout()
        self.history: list[dict[str, float]] = []
        self._obs = env.reset(seed=seed)

    def _collect(self) -> dict[str, np.ndarray]:
        self.rollout.clear()
        for _ in range(self.cfg.num_steps_per_env):
            values = self.ppo.value.predict(self._obs)
            actions = self.ppo.policy.act(self._obs, rng=self.ppo.rng)
            logp = self.ppo.policy.log_prob(self._obs, actions)
            obs, rewards, dones, _info = self.env.step(actions)
            self.rollout.obs.append(self._obs)
            self.rollout.actions.append(actions)
            self.rollout.logp.append(logp)
            self.rollout.values.append(values)
            self.rollout.rewards.append(rewards)
            self.rollout.dones.append(dones.astype(np.float64))
            self._obs = obs
        return self.rollout.stacked()

    def learn(self, iterations: int) -> list[dict[str, float]]:
        for iteration in range(1, iterations + 1):
            batch = self._collect()
            last_values = self.ppo.value.predict(self._obs)
            stats = self.ppo.update(batch, last_values)
            stats["iteration"] = iteration
            stats["mean_reward"] = float(np.mean(batch["rewards"]))
            stats["mean_episode_return"] = float(self.env.mean_episode_return())
            stats["mean_episode_length"] = float(self.env.mean_episode_length())
            self.history.append(stats)
            if self.log_every and (iteration % self.log_every == 0 or iteration == 1):
                print(
                    f"  iter {iteration:4d} | reward {stats['mean_reward']:7.4f} "
                    f"| ep_return {stats['mean_episode_return']:8.3f} "
                    f"| ep_len {stats['mean_episode_length']:6.1f} "
                    f"| kl {stats['kl']:+.4f} | lr {stats['learning_rate']:.2e}"
                )
        return self.history

    def evaluate(self, episodes: int = 20, deterministic: bool = True, seed: int | None = None) -> dict[str, float]:
        return self.env.evaluate(self.ppo.policy, episodes=episodes, deterministic=deterministic, seed=seed)
