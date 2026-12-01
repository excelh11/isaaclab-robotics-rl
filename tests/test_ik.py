"""미분 역기구학 검사: 수렴, 감쇠, 명령 규약."""

from __future__ import annotations

import unittest

import mujoco
import numpy as np

from rl_lab import mathx
from rl_lab.ik import DifferentialIKController, DifferentialIKControllerCfg
from rl_lab.envs.arm_reach import MODEL_PATH


def two_link_jacobian(q: np.ndarray, lengths=(0.4, 0.3)) -> tuple[np.ndarray, np.ndarray]:
    """평면 2축 팔의 손끝 위치와 야코비안(해석해)."""
    l1, l2 = lengths
    x = l1 * np.cos(q[0]) + l2 * np.cos(q[0] + q[1])
    z = l1 * np.sin(q[0]) + l2 * np.sin(q[0] + q[1])
    jacobian = np.array(
        [
            [-l1 * np.sin(q[0]) - l2 * np.sin(q[0] + q[1]), -l2 * np.sin(q[0] + q[1])],
            [l1 * np.cos(q[0]) + l2 * np.cos(q[0] + q[1]), l2 * np.cos(q[0] + q[1])],
        ]
    )
    return np.array([x, z]), jacobian


class DifferentialIKTest(unittest.TestCase):
    def test_planar_reach_converges(self) -> None:
        controller = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="position", ik_method="dls", ik_params={"lambda_val": 0.05}),
            num_envs=1,
        )
        q = np.array([[0.2, 0.4]])
        target_2d = np.array([0.45, 0.35])
        target = np.array([[target_2d[0], 0.0, target_2d[1]]])
        for _ in range(300):
            position_2d, jacobian_2d = two_link_jacobian(q[0])
            position = np.array([[position_2d[0], 0.0, position_2d[1]]])
            jacobian = np.zeros((1, 3, 2))
            jacobian[0, 0, :] = jacobian_2d[0]
            jacobian[0, 2, :] = jacobian_2d[1]
            controller.set_command(target)
            q_new = controller.compute(position, np.array([[1.0, 0.0, 0.0, 0.0]]), jacobian, q)
            q = q + np.clip(q_new - q, -0.05, 0.05)
        position_2d, _ = two_link_jacobian(q[0])
        self.assertLess(float(np.linalg.norm(position_2d - target_2d)), 1e-3)

    def test_damping_limits_step_near_singularity(self) -> None:
        stiff = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="position", ik_method="dls", ik_params={"lambda_val": 0.5}),
            num_envs=1,
        )
        weak = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="position", ik_method="dls", ik_params={"lambda_val": 0.01}),
            num_envs=1,
        )
        jacobian = np.zeros((1, 3, 2))
        jacobian[0, :2, 0] = [1.0, 0.0]
        error_command = np.array([[0.1, 0.0, 0.0]])
        q = np.zeros((1, 2))
        stiff.set_command(error_command)
        weak.set_command(error_command)
        stiff_step = stiff.compute(np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0, 0.0]]), jacobian, q)
        weak_step = weak.compute(np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0, 0.0]]), jacobian, q)
        self.assertLess(float(np.linalg.norm(stiff_step)), float(np.linalg.norm(weak_step)))

    def test_pose_command_shape_is_validated(self) -> None:
        controller = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose"), num_envs=2)
        with self.assertRaises(ValueError):
            controller.set_command(np.zeros((2, 5)))
        controller.set_command(np.tile(np.array([0.1, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]), (2, 1)))
        np.testing.assert_allclose(controller.desired_pose[:, :3], np.tile([0.1, 0.0, 0.2], (2, 1)))

    def test_relative_mode_accumulates(self) -> None:
        controller = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True), num_envs=1
        )
        position = np.array([[0.2, 0.0, 0.3]])
        quat = np.array([[1.0, 0.0, 0.0, 0.0]])
        controller.set_command(np.array([[0.05, 0.0, -0.02, 0.0, 0.0, 0.1]]), position, quat)
        np.testing.assert_allclose(controller.desired_pose[:, :3], [[0.25, 0.0, 0.28]], atol=1e-12)
        angle = mathx.quat_to_rotvec(controller.desired_pose[:, 3:])
        np.testing.assert_allclose(angle, [[0.0, 0.0, 0.1]], atol=1e-9)


class ArmModelTest(unittest.TestCase):
    def test_jacobian_matches_finite_difference(self) -> None:
        model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        data = mujoco.MjData(model)
        site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp"))
        data.qpos[:3] = [0.4, 0.3, 1.9]
        mujoco.mj_forward(model, data)
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        epsilon = 1e-6
        for joint in range(3):
            data.qpos[joint] += epsilon
            mujoco.mj_forward(model, data)
            plus = data.site_xpos[site].copy()
            data.qpos[joint] -= 2 * epsilon
            mujoco.mj_forward(model, data)
            minus = data.site_xpos[site].copy()
            data.qpos[joint] += epsilon
            mujoco.mj_forward(model, data)
            numeric = (plus - minus) / (2 * epsilon)
            np.testing.assert_allclose(jacp[:, joint], numeric, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
