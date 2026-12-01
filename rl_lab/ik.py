"""미분 역기구학(Differential IK) 계산.

``isaaclab.controllers.DifferentialIKController``의 규약을 그대로 옮겼습니다.

    Δq = J^† Δx,   q_desired = q_current + Δq

역행렬 방법은 공식 문서에 있는 네 가지(pinv, svd, trans, dls)를 모두 지원하고,
감쇠 최소자승(dls)의 감쇠 계수 기본값도 문서와 같은 0.01입니다.

행동 항목으로 쓸 때는 ``command_type="pose"``, ``use_relative_mode=True``로 두고
정규화된 행동(Δx, Δθ)을 받아 관절 목표각을 만듭니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import mathx


@dataclass
class DifferentialIKControllerCfg:
    command_type: str = "pose"  # "position" | "pose"
    use_relative_mode: bool = False
    ik_method: str = "dls"  # "pinv" | "svd" | "trans" | "dls"
    ik_params: dict[str, float] = field(default_factory=lambda: {"lambda_val": 0.01})


class DifferentialIKController:
    def __init__(self, cfg: DifferentialIKControllerCfg, num_envs: int, action_dim: int = 6):
        if cfg.command_type not in ("position", "pose"):
            raise ValueError(f"command_type은 position 또는 pose여야 합니다: {cfg.command_type}")
        if cfg.ik_method not in ("pinv", "svd", "trans", "dls"):
            raise ValueError(f"지원하지 않는 ik_method: {cfg.ik_method}")
        self.cfg = cfg
        self.num_envs = int(num_envs)
        # 절대 자세 명령은 위치 3 + quaternion 4 = 7, 상대 명령은 위치 3 + 회전 3 = 6입니다.
        if cfg.command_type == "position":
            self.command_dim = 3
        else:
            self.command_dim = 6 if cfg.use_relative_mode else 7
        self.action_dim = int(action_dim)
        self.command = np.zeros((self.num_envs, self.command_dim))
        if self.command_dim == 7:
            self.command[:, 3] = 1.0
        self.desired_pose = np.zeros((self.num_envs, 7))
        self.desired_pose[:, 3] = 1.0

    def reset(self, env_ids: np.ndarray | None = None) -> None:
        ids = np.arange(self.num_envs) if env_ids is None else np.asarray(env_ids)
        self.command[ids] = 0.0

    def set_command(self, command: np.ndarray, ee_pos: np.ndarray | None = None, ee_quat: np.ndarray | None = None) -> None:
        command = np.asarray(command, dtype=np.float64)
        if command.shape != (self.num_envs, self.command_dim):
            raise ValueError(f"명령 모양이 ({self.num_envs}, {self.command_dim})가 아닙니다: {command.shape}")
        self.command = command
        if self.cfg.command_type == "position":
            if self.cfg.use_relative_mode:
                if ee_pos is None:
                    raise ValueError("상대 모드에서는 현재 손끝 위치가 필요합니다")
                self.desired_pose[:, :3] = ee_pos + command[:, :3]
            else:
                self.desired_pose[:, :3] = command[:, :3]
            if ee_quat is not None:
                self.desired_pose[:, 3:] = ee_quat
            return
        if self.cfg.use_relative_mode:
            if ee_pos is None or ee_quat is None:
                raise ValueError("상대 모드에서는 현재 손끝 자세가 필요합니다")
            self.desired_pose[:, :3] = ee_pos + command[:, :3]
            self.desired_pose[:, 3:] = mathx.quat_mul(mathx.quat_from_rotvec(command[:, 3:]), ee_quat)
        else:
            self.desired_pose[:, :3] = command[:, :3]
            self.desired_pose[:, 3:] = command[:, 3:]
            norm = np.linalg.norm(self.desired_pose[:, 3:], axis=-1, keepdims=True)
            self.desired_pose[:, 3:] /= np.clip(norm, 1e-9, None)

    def compute(
        self,
        ee_pos: np.ndarray,
        ee_quat: np.ndarray,
        jacobian: np.ndarray,
        joint_pos: np.ndarray,
    ) -> np.ndarray:
        """현재 손끝 자세와 야코비안으로 관절 목표각을 계산합니다.

        jacobian은 ``(num_envs, 6, num_joints)``, joint_pos는 ``(num_envs, num_joints)``입니다.
        """
        error = np.zeros((self.num_envs, 6))
        error[:, :3] = self.desired_pose[:, :3] - ee_pos
        if self.cfg.command_type == "pose":
            error[:, 3:] = mathx.quat_error(ee_quat, self.desired_pose[:, 3:])
            delta_q = self._solve(jacobian, error)
        else:
            delta_q = self._solve(jacobian[:, :3], error[:, :3])
        return joint_pos + delta_q

    def _solve(self, jacobian: np.ndarray, error: np.ndarray) -> np.ndarray:
        method = self.cfg.ik_method
        k_val = float(self.cfg.ik_params.get("k_val", 1.0))
        if method == "pinv":
            delta = np.einsum("nij,nj->ni", np.linalg.pinv(jacobian), error)
        elif method == "svd":
            threshold = float(self.cfg.ik_params.get("min_singular_value", 1e-5))
            delta = _svd_inverse_solve(jacobian, error, threshold)
        elif method == "trans":
            delta = np.einsum("nji,nj->ni", jacobian, error)
        else:  # dls
            lambda_val = float(self.cfg.ik_params.get("lambda_val", 0.01))
            jjt = jacobian @ np.swapaxes(jacobian, -1, -2)
            damping = (lambda_val**2) * np.eye(jjt.shape[-1])[None, :, :]
            solved = np.linalg.solve(jjt + damping, error[..., None])[..., 0]
            delta = np.einsum("nji,nj->ni", jacobian, solved)
        return k_val * delta

    def position_error(self, ee_pos: np.ndarray) -> np.ndarray:
        return np.linalg.norm(self.desired_pose[:, :3] - ee_pos, axis=-1)


def _svd_inverse_solve(jacobian: np.ndarray, error: np.ndarray, min_singular_value: float) -> np.ndarray:
    out = np.zeros((jacobian.shape[0], jacobian.shape[2]))
    for index in range(jacobian.shape[0]):
        u, s, vt = np.linalg.svd(jacobian[index], full_matrices=False)
        s_inv = np.where(s < min_singular_value, 0.0, 1.0 / np.clip(s, min_singular_value, None))
        out[index] = vt.T @ (s_inv * (u.T @ error[index]))
    return out
