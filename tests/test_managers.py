"""manager 구성 검사: 보상 가중치·dt, 종료 구분, 이벤트 모드, 명령 재샘플, 행동 스케일."""

from __future__ import annotations

import unittest

import numpy as np

from rl_lab.managers import (
    ActionManager,
    CommandManager,
    CommandRange,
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


class FakeEnv:
    def __init__(self, num_envs: int = 3) -> None:
        self.num_envs = num_envs
        self.episode_length = np.array([0, 5, 10])
        self.max_episode_steps = 10
        self.value = np.array([1.0, 2.0, 3.0])
        self.joint_pos = np.zeros((num_envs, 2))
        self.phase = np.zeros((num_envs, 2))
        self.events: list[tuple[str, int]] = []
        self.episode_seconds = np.zeros(num_envs)


class ManagerTest(unittest.TestCase):
    def test_reward_scales_by_weight_and_dt(self) -> None:
        env = FakeEnv()
        manager = RewardManager(
            {
                "double": RewardTerm(lambda e: e.value, weight=2.0),
                "unit": RewardTerm(lambda e: e.value, weight=1.0),
            },
            dt=0.05,
        )
        total, terms = manager.compute(env)
        np.testing.assert_allclose(terms["double"], 2.0 * env.value * 0.05)
        np.testing.assert_allclose(total, 3.0 * env.value * 0.05)
        self.assertEqual(manager.weights(), {"double": 2.0, "unit": 1.0})

    def test_termination_separates_time_out(self) -> None:
        env = FakeEnv()
        long_episode = np.array([False, False, True])
        manager = TerminationManager(
            {
                "fell": TerminationTerm(lambda e: e.value > 2.5),
                "time_out": TerminationTerm(lambda e: e.episode_length >= e.max_episode_steps, time_out=True),
            }
        )
        terminated, time_out, detail = manager.compute(env)
        np.testing.assert_array_equal(terminated, long_episode)
        np.testing.assert_array_equal(time_out, long_episode)
        self.assertIn("fell", detail)

    def test_observation_terms_concatenate_and_scale(self) -> None:
        env = FakeEnv()
        manager = ObservationManager(
            {
                "policy": ObsGroup(
                    terms={
                        "pos": ObsTerm(lambda e: e.joint_pos, scale=2.0),
                        "phase": ObsTerm(lambda e: e.phase),
                    }
                )
            }
        )
        obs = manager.compute(env, "policy")
        self.assertEqual(obs.shape, (3, 4))
        np.testing.assert_allclose(obs, 0.0)

    def test_observation_noise_only_when_enabled(self) -> None:
        env = FakeEnv()
        cleaned = ObservationManager({"policy": ObsGroup({"pos": ObsTerm(lambda e: e.joint_pos)}, enable_corruption=False)})
        noisy = ObservationManager({"policy": ObsGroup({"pos": ObsTerm(lambda e: e.joint_pos, noise_std=0.5)})})
        rng = np.random.default_rng(0)
        np.testing.assert_allclose(cleaned.compute(env, "policy", rng), 0.0)
        self.assertGreater(float(np.abs(noisy.compute(env, "policy", rng)).max()), 0.0)

    def test_event_modes_and_counts(self) -> None:
        env = FakeEnv()

        def record(e, ids, rng, tag: str) -> None:
            e.events.append((tag, len(ids)))

        manager = EventManager(
            {
                "start": EventTerm(record, mode="startup", params={"tag": "start"}),
                "reset": EventTerm(record, mode="reset", params={"tag": "reset"}),
                "push": EventTerm(record, mode="interval", params={"tag": "push"}, interval_range_s=(0.1, 0.1)),
            },
            num_envs=3,
            rng=np.random.default_rng(0),
        )
        manager.apply(env, "startup")
        manager.apply(env, "reset", np.array([1]))
        env.episode_seconds = np.array([0.2, 0.0, 0.15])
        manager.step_intervals(env, 0.0)
        self.assertEqual(env.events[0], ("start", 3))
        self.assertEqual(env.events[1], ("reset", 1))
        self.assertEqual(manager.applied_counts["push"], 2)

    def test_command_resampling_time_and_range(self) -> None:
        manager = CommandManager(
            "base_velocity",
            {"lin_vel_x": CommandRange(-0.5, 0.5), "ang_vel_z": CommandRange(-1.0, 1.0)},
            num_envs=64,
            rng=np.random.default_rng(0),
            resampling_time_s=2.0,
        )
        manager.sample()
        command = manager.get("base_velocity")
        self.assertEqual(command.shape, (64, 2))
        self.assertTrue(np.all(np.abs(command[:, 0]) <= 0.5))
        self.assertTrue(np.all(np.abs(command[:, 1]) <= 1.0))
        before = command.copy()
        manager.step(1.0)
        np.testing.assert_allclose(manager.get("base_velocity"), before)
        manager.step(1.01)
        self.assertFalse(np.allclose(manager.get("base_velocity"), before))

    def test_action_scaling_and_clip(self) -> None:
        manager = ActionManager({"joint": JointPositionAction("joint", np.array([0.1, -0.2]), scale=0.4)})
        processed = manager.process(np.array([[2.0, -2.0]]))["joint"]
        np.testing.assert_allclose(processed, [[0.5, -0.6]])
        self.assertEqual(manager.action_dim, 2)


if __name__ == "__main__":
    unittest.main()
