"""MuJoCo 환경 검사: 관측 규격, 접촉 센서, 레이 캐스터, 과제 성공 판정."""

from __future__ import annotations

import unittest

import numpy as np

from rl_lab.envs import ArmPickPlace, ArmReachEnv, BipedStandEnv, CartPoleEnv, LidarNavEnv, ScriptedBalancePolicy


class CartPoleEnvTest(unittest.TestCase):
    def test_observation_and_action_shape(self) -> None:
        env = CartPoleEnv(num_envs=3, seed=0, max_episode_steps=50)
        obs = env.reset(seed=1)
        self.assertEqual(obs.shape, (3, env.observation_dim))
        obs, rewards, dones, info = env.step(np.zeros((3, 1)))
        self.assertEqual(obs.shape, (3, env.observation_dim))
        self.assertEqual(rewards.shape, (3,))
        self.assertIn("upright", info["reward_terms"])

    def test_pole_falls_without_control(self) -> None:
        env = CartPoleEnv(num_envs=1, seed=0, max_episode_steps=500, observation_noise=0.0)
        env.reset(seed=2)
        for _ in range(500):
            _, _, done, _ = env.step(np.zeros((1, 1)))
            if done[0]:
                break
        self.assertTrue(done[0])
        self.assertLess(env.completed_lengths[-1], env.max_episode_steps)


class ArmReachEnvTest(unittest.TestCase):
    def test_target_within_workspace(self) -> None:
        env = ArmReachEnv(num_envs=8, seed=0)
        env.reset(seed=4)
        self.assertTrue(np.all(env.target[:, 0] >= 0.25) and np.all(env.target[:, 0] <= 0.45))
        self.assertTrue(np.all(env.target[:, 1] >= 0.28) and np.all(env.target[:, 1] <= 0.52))

    def test_action_moves_tcp(self) -> None:
        env = ArmReachEnv(num_envs=1, seed=0, observation_noise=0.0)
        env.reset(seed=5)
        before = env.tcp_plane().copy()
        for _ in range(10):
            env.step(np.ones((1, 3)))
        self.assertGreater(float(np.linalg.norm(env.tcp_plane() - before)), 0.01)

    def test_success_metric_uses_two_centimeters(self) -> None:
        env = ArmReachEnv(num_envs=1, seed=0)
        env.reset(seed=6)
        env.target[0] = env.tcp_plane()[0]
        self.assertEqual(env._metrics(0)["success"], 1.0)
        env.target[0] = env.tcp_plane()[0] + np.array([0.05, 0.0])
        self.assertEqual(env._metrics(0)["success"], 0.0)


class BipedEnvTest(unittest.TestCase):
    def test_feet_touch_ground_and_body_stays_up(self) -> None:
        env = BipedStandEnv(num_envs=2, seed=0, max_episode_steps=200, push_interval_s=(99.0, 100.0))
        env.reset(seed=7)
        policy = ScriptedBalancePolicy()
        obs = env.reset(seed=7)
        for _ in range(150):
            obs, _, _, _ = env.step(policy.act(obs))
        self.assertGreater(float(env.base_pos_w[:, 2].min()), 0.85)
        self.assertGreater(float(env.contact_force("left_foot")[:, 2].min()), 1.0)
        self.assertGreater(float(env.contact_force("right_foot")[:, 2].min()), 1.0)
        self.assertLess(float(np.abs(env.contact_air_time("left_foot")).max()), 1e-9)

    def test_joint_positions_are_managed(self) -> None:
        env = BipedStandEnv(num_envs=1, seed=0, max_episode_steps=20)
        env.reset(seed=8)
        self.assertEqual(env.joint_pos.shape, (1, 6))
        self.assertTrue(np.all(env.joint_pos >= env.soft_joint_pos_limits[:, 0] - 0.01))
        self.assertTrue(np.all(env.joint_pos <= env.soft_joint_pos_limits[:, 1] + 0.01))


class LidarNavEnvTest(unittest.TestCase):
    def test_range_image_and_sectors(self) -> None:
        env = LidarNavEnv(num_envs=2, seed=0)
        env.reset(seed=9)
        self.assertEqual(env.range_image.shape, (2, 72))
        self.assertTrue(np.all(env.range_image >= 0.0))
        self.assertTrue(np.all(env.range_image <= env.max_range + 1e-9))
        np.testing.assert_allclose(env.sector_range, env.range_image[:, env._sector_index])
        self.assertAlmostEqual(float(env.min_range.min()), float(env.range_image.min()))

    def test_driving_into_wall_sets_collision(self) -> None:
        env = LidarNavEnv(num_envs=1, seed=0, max_episode_steps=400)
        env.reset(seed=10)
        env.pose[0] = [3.6, 0.0, 0.0]
        env.goal[0] = [4.6, 0.0]
        env._set_pose(0)
        for _ in range(60):
            env._apply_action(0, np.array([1.0, 0.0]))
            if env.collided[0]:
                break
        self.assertTrue(env.collided[0])
        self.assertLess(float(env.min_range[0]), 0.2)


class PickPlaceTest(unittest.TestCase):
    def test_pick_and_place_succeeds(self) -> None:
        runner = ArmPickPlace(seed=0)
        result = runner.run_episode(cube_x=0.34)
        self.assertTrue(result.success)
        self.assertLess(result.tray_offset_mm, 50.0)
        self.assertLess(result.final_error_mm, 30.0)


if __name__ == "__main__":
    unittest.main()
