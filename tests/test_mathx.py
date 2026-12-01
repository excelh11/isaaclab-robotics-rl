"""회전·각도·보상 커널 계산 검사."""

from __future__ import annotations

import unittest

import numpy as np

from rl_lab import mathx


class QuaternionTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        quat = rng.normal(size=(16, 4))
        self.quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
        vec = rng.normal(size=(16, 3))
        self.vec = vec

    def test_apply_matches_matrix(self) -> None:
        rotated = mathx.quat_apply(self.quat, self.vec)
        matrix = mathx.quat_to_rotmat(self.quat)
        expected = np.einsum("nij,nj->ni", matrix, self.vec)
        np.testing.assert_allclose(rotated, expected, atol=1e-10)

    def test_inverse_recovers_vector(self) -> None:
        rotated = mathx.quat_apply(self.quat, self.vec)
        restored = mathx.quat_apply_inverse(self.quat, rotated)
        np.testing.assert_allclose(restored, self.vec, atol=1e-10)

    def test_euler_roundtrip(self) -> None:
        roll = np.array([0.2, -0.4, 1.1])
        pitch = np.array([0.1, 0.3, -0.7])
        yaw = np.array([-2.9, 0.5, 3.0])
        quat = mathx.quat_from_euler_xyz(roll, pitch, yaw)
        rotvec = mathx.quat_to_rotvec(mathx.quat_conj(quat))
        restored = mathx.quat_from_rotvec(-rotvec)
        np.testing.assert_allclose(np.abs(np.sum(quat * restored, axis=-1)), 1.0, atol=1e-8)

    def test_rotmat_roundtrip(self) -> None:
        matrix = mathx.quat_to_rotmat(self.quat)
        quat = mathx.rotmat_to_quat(matrix)
        np.testing.assert_allclose(np.abs(np.sum(quat * self.quat, axis=-1)), 1.0, atol=1e-8)

    def test_quat_error_is_zero_for_same_rotation(self) -> None:
        error = mathx.quat_error(self.quat, self.quat)
        np.testing.assert_allclose(error, 0.0, atol=1e-9)

    def test_yaw_frame_velocity_ignores_pitch(self) -> None:
        quat = mathx.quat_from_euler_xyz(np.array([0.4]), np.array([0.3]), np.array([np.pi / 2]))
        velocity = np.array([[1.0, 0.0, 0.0]])
        local = mathx.yaw_frame_velocity(quat, velocity)
        np.testing.assert_allclose(local, [[0.0, -1.0, 0.0]], atol=1e-9)

    def test_yaw_quat_only_keeps_yaw(self) -> None:
        quat = mathx.quat_from_euler_xyz(np.array([0.5]), np.array([-0.2]), np.array([0.9]))
        yaw_only = mathx.yaw_quat(quat)
        matrix = mathx.quat_to_rotmat(yaw_only)
        self.assertAlmostEqual(float(matrix[0, 0, 2]), 0.0, places=9)
        self.assertAlmostEqual(float(matrix[0, 2, 2]), 1.0, places=9)


class KernelTest(unittest.TestCase):
    def test_exp_kernel_values(self) -> None:
        self.assertAlmostEqual(float(mathx.exp_kernel(np.array([0.0]), 0.5)[0]), 1.0)
        self.assertAlmostEqual(float(mathx.exp_kernel(np.array([0.25]), 0.5)[0]), np.exp(-1.0), places=12)
        self.assertAlmostEqual(float(mathx.exp_kernel(np.array([1.0]), 0.5)[0]), np.exp(-4.0), places=12)

    def test_exp_kernel_matches_reference_formula(self) -> None:
        squared_error = np.array([0.0, 0.01, 0.09, 0.5])
        std = 0.3
        expected = np.exp(-squared_error / std**2)
        np.testing.assert_allclose(mathx.exp_kernel(squared_error, std), expected)

    def test_normalize_angle_range(self) -> None:
        angles = np.array([-3 * np.pi, -np.pi, 0.0, np.pi, 3 * np.pi])
        wrapped = mathx.normalize_angle(angles)
        self.assertTrue(np.all(wrapped >= -np.pi) and np.all(wrapped < np.pi + 1e-12))


if __name__ == "__main__":
    unittest.main()
