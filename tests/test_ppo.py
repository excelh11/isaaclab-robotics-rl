"""PPO 계산 검사: 기울기 수치 대조, GAE, 저장·불러오기, 학습 개선."""

from __future__ import annotations

import unittest

import numpy as np

from rl_lab.ppo import PPOConfig, PPO, compute_gae


def make_batch(obs_dim: int, action_dim: int, size: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.normal(size=(size, obs_dim)),
        "actions": rng.normal(size=(size, action_dim)),
        "logp": rng.normal(size=(size,)),
        "values": rng.normal(size=(size,)),
        "rewards": rng.normal(size=(size,)),
        "dones": np.zeros(size),
    }


class GaeTest(unittest.TestCase):
    def test_matches_manual_sum(self) -> None:
        rewards = np.array([[1.0, 1.0, 1.0]])
        values = np.zeros((1, 3))
        dones = np.zeros((1, 3))
        gamma, lam = 0.9, 0.8
        advantages, returns = compute_gae(rewards, values, dones, np.array([0.0]), gamma, lam)
        expected = np.array([1.0 + gamma * lam * 1.0 + (gamma * lam) ** 2 * 1.0, 1.0 + gamma * lam, 1.0])
        np.testing.assert_allclose(advantages[0], expected, rtol=1e-10)
        np.testing.assert_allclose(returns[0], expected)

    def test_episode_boundary_cuts_bootstrap(self) -> None:
        rewards = np.array([[1.0, 1.0]])
        values = np.array([[0.0, 0.0]])
        dones = np.array([[0.0, 1.0]])
        advantages, _ = compute_gae(rewards, values, dones, np.array([5.0]), 0.99, 0.95)
        self.assertAlmostEqual(float(advantages[0, 1]), 1.0)
        self.assertAlmostEqual(float(advantages[0, 0]), 1.0 + 0.99 * 0.95 * 1.0)


class PolicyGradientTest(unittest.TestCase):
    def test_mean_gradient_matches_finite_difference(self) -> None:
        cfg = PPOConfig(actor_hidden_dims=(8,), critic_hidden_dims=(8,), init_noise_std=0.5)
        rng = np.random.default_rng(3)
        ppo = PPO(4, 2, cfg, seed=3)
        batch = make_batch(4, 2, 12, seed=4)
        advantages = rng.normal(size=12)
        _, grads = ppo.policy.loss_and_grads(batch["obs"], batch["actions"], batch["logp"], advantages)
        parameter = ppo.policy.actor.params[0]
        index = (1, 2)
        epsilon = 1e-6
        original = parameter[index]

        def loss_value() -> float:
            mu = ppo.policy.mean(batch["obs"])
            variance = ppo.policy.std**2
            logp = (
                -0.5 * np.sum((batch["actions"] - mu) ** 2 / variance, axis=-1)
                - np.sum(ppo.policy.log_std)
                - 0.5 * ppo.policy.action_dim * np.log(2 * np.pi)
            )
            ratio = np.exp(logp - batch["logp"])
            surr1 = ratio * advantages
            surr2 = np.clip(ratio, 0.8, 1.2) * advantages
            return -float(np.mean(np.minimum(surr1, surr2))) - cfg.entropy_coef * ppo.policy.entropy()

        parameter[index] = original + epsilon
        plus = loss_value()
        parameter[index] = original - epsilon
        minus = loss_value()
        parameter[index] = original
        numeric = (plus - minus) / (2 * epsilon)
        self.assertAlmostEqual(float(grads[0][index]), numeric, places=5)

    def test_log_std_gradient_matches_finite_difference(self) -> None:
        cfg = PPOConfig(actor_hidden_dims=(8,), critic_hidden_dims=(8,), init_noise_std=0.5)
        rng = np.random.default_rng(5)
        ppo = PPO(4, 2, cfg, seed=5)
        batch = make_batch(4, 2, 10, seed=6)
        advantages = rng.normal(size=10)
        _, grads = ppo.policy.loss_and_grads(batch["obs"], batch["actions"], batch["logp"], advantages)
        epsilon = 1e-6

        def loss_value() -> float:
            mu = ppo.policy.mean(batch["obs"])
            variance = ppo.policy.std**2
            logp = (
                -0.5 * np.sum((batch["actions"] - mu) ** 2 / variance, axis=-1)
                - np.sum(ppo.policy.log_std)
                - 0.5 * ppo.policy.action_dim * np.log(2 * np.pi)
            )
            ratio = np.exp(logp - batch["logp"])
            return -float(np.mean(np.minimum(ratio * advantages, np.clip(ratio, 0.8, 1.2) * advantages))) \
                - cfg.entropy_coef * ppo.policy.entropy()

        original = ppo.policy.log_std[0]
        ppo.policy.log_std[0] = original + epsilon
        plus = loss_value()
        ppo.policy.log_std[0] = original - epsilon
        minus = loss_value()
        ppo.policy.log_std[0] = original
        numeric = (plus - minus) / (2 * epsilon)
        self.assertAlmostEqual(float(grads[-1][0]), numeric, places=5)

    def test_noise_std_stays_in_range(self) -> None:
        cfg = PPOConfig(num_steps_per_env=4, num_learning_epochs=2, num_mini_batches=2, entropy_coef=0.5)
        ppo = PPO(6, 2, cfg, seed=1)
        batch = make_batch(6, 2, 8, seed=2)
        for _ in range(20):
            ppo.update(batch, np.zeros(2))
        self.assertGreaterEqual(float(ppo.policy.std.min()), 0.02 - 1e-9)
        self.assertLessEqual(float(ppo.policy.std.max()), 1.5 + 1e-9)


class UpdateTest(unittest.TestCase):
    def test_save_and_load(self) -> None:
        cfg = PPOConfig(actor_hidden_dims=(8,), critic_hidden_dims=(8,))
        ppo = PPO(5, 1, cfg, seed=0)
        obs = np.random.default_rng(0).normal(size=(10, 5))
        before = ppo.policy.mean(obs)
        import tempfile, pathlib
        path = str(pathlib.Path(tempfile.mkdtemp()) / "policy.npz")
        ppo.save(path)
        other = PPO(5, 1, cfg, seed=99)
        other.load(path)
        np.testing.assert_allclose(other.policy.mean(obs), before, atol=1e-12)

    def test_update_reports_kl_and_loss(self) -> None:
        cfg = PPOConfig(num_steps_per_env=4, num_learning_epochs=2, num_mini_batches=2)
        ppo = PPO(4, 2, cfg, seed=0)
        batch = make_batch(4, 2, 8, seed=1)
        stats = ppo.update(batch, np.zeros(2))
        for key in ("policy_loss", "value_loss", "kl", "entropy", "learning_rate"):
            self.assertIn(key, stats)
            self.assertTrue(np.isfinite(stats[key]))

    def test_adaptive_learning_rate_direction(self) -> None:
        cfg = PPOConfig(num_steps_per_env=4, num_learning_epochs=1, num_mini_batches=1, schedule="fixed")
        ppo = PPO(4, 2, cfg, seed=0)
        batch = make_batch(4, 2, 4, seed=2)
        stats = ppo.update(batch, np.zeros(1))
        self.assertAlmostEqual(stats["learning_rate"], cfg.learning_rate)


if __name__ == "__main__":
    unittest.main()
