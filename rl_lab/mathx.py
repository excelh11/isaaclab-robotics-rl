"""회전·각도·지수 커널 계산을 한 곳에 모은 모듈.

Isaac Lab은 강화학습 보상과 관측을 quaternion(w, x, y, z) 기준으로 계산하고,
``isaaclab.utils.math``의 함수 이름을 그대로 씁니다. 이 모듈은 같은 규약을 numpy로
옮겨 두어, GPU 워크스테이션에서 쓰는 보상식과 CPU 검증 코드가 같은 수식을
공유하도록 만듭니다.
"""

from __future__ import annotations

import numpy as np

WXYZ = "wxyz"


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """두 quaternion의 곱. 마지막 축이 (w, x, y, z)입니다."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    out = q.copy()
    out[..., 0] = q[..., 0]
    out[..., 1:] = -q[..., 1:]
    return out


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """quaternion이 나타내는 회전을 벡터에 적용합니다."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    q_vec = q[..., 1:]
    t = 2.0 * np.cross(q_vec, v)
    return v + q[..., :1] * t + np.cross(q_vec, t)


def quat_apply_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return quat_apply(quat_conj(q), v)


def quat_from_euler_xyz(roll, pitch, yaw) -> np.ndarray:
    """XYZ 순서의 오일러 각을 quaternion으로 바꿉니다(오른손 회전)."""
    roll = np.asarray(roll, dtype=np.float64)
    pitch = np.asarray(pitch, dtype=np.float64)
    yaw = np.asarray(yaw, dtype=np.float64)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    return np.stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        axis=-1,
    )


def yaw_quat(q: np.ndarray) -> np.ndarray:
    """회전에서 yaw 성분만 남긴 quaternion."""
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = np.moveaxis(q, -1, 0)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    out = np.zeros_like(q)
    out[..., 0] = np.cos(yaw * 0.5)
    out[..., 3] = np.sin(yaw * 0.5)
    return out


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=-2,
    )


def rotmat_to_quat(m: np.ndarray) -> np.ndarray:
    """회전행렬을 quaternion으로 바꿉니다(Shepperd 방법)."""
    m = np.asarray(m, dtype=np.float64)
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    quat = np.zeros(m.shape[:-2] + (4,))
    case0 = trace > 0.0
    s = np.sqrt(np.clip(trace, 0.0, None) + 1.0) * 2.0
    quat[case0, 0] = 0.25 * s[case0]
    quat[case0, 1] = (m[case0, 2, 1] - m[case0, 1, 2]) / s[case0]
    quat[case0, 2] = (m[case0, 0, 2] - m[case0, 2, 0]) / s[case0]
    quat[case0, 3] = (m[case0, 1, 0] - m[case0, 0, 1]) / s[case0]
    rest = ~case0
    if np.any(rest):
        diag = np.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]], axis=-1)
        idx = np.argmax(np.where(rest[..., None], diag, -np.inf), axis=-1)
        for k in range(3):
            mask = rest & (idx == k)
            if not np.any(mask):
                continue
            i, j = (k + 1) % 3, (k + 2) % 3
            s = np.sqrt(np.clip(1.0 + m[mask, k, k] - m[mask, i, i] - m[mask, j, j], 1e-12, None)) * 2.0
            quat[mask, 0] = (m[mask, j, i] - m[mask, i, j]) / s
            quat[mask, k + 1] = 0.25 * s
            quat[mask, i + 1] = (m[mask, i, k] + m[mask, k, i]) / s
            quat[mask, j + 1] = (m[mask, j, k] + m[mask, k, j]) / s
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = quat / np.clip(norm, 1e-12, None)
    quat[..., :] *= np.where(quat[..., :1] < 0.0, -1.0, 1.0)
    return quat


def quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    """회전축-각(rotation vector)을 quaternion으로 바꿉니다."""
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    axis = np.where(angle > 1e-9, rotvec / np.clip(angle, 1e-9, None), 0.0)
    half = angle * 0.5
    return np.concatenate([np.cos(half), axis * np.sin(half)], axis=-1)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """quaternion을 회전축-각(rotation vector)으로 바꿉니다."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    q = np.where(q[..., :1] < 0.0, -q, q)
    w = np.clip(q[..., 0], -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(np.clip(1.0 - w * w, 0.0, None))
    axis = np.where(s[..., None] > 1e-9, q[..., 1:] / np.clip(s, 1e-9, None)[..., None], 0.0)
    return axis * angle[..., None]


def quat_error(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a``에서 ``b``로 가는 회전 벡터."""
    return quat_to_rotvec(quat_mul(b, quat_conj(a)))


def normalize_angle(angle: np.ndarray) -> np.ndarray:
    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def exp_kernel(squared_error: np.ndarray, std: float) -> np.ndarray:
    """``exp(-e / std^2)`` 꼴의 보상 커널.

    Isaac Lab의 ``track_lin_vel_xy_yaw_frame_exp``, ``position_command_error_exp``처럼
    이름이 ``_exp``로 끝나는 추종 보상은 모두 이 형태입니다. 오차가 0이면 1,
    std만큼 벗어나면 e^-1, 두 배 벗어나면 e^-4로 줄어듭니다.
    """
    return np.exp(-np.asarray(squared_error, dtype=np.float64) / (std * std))


def yaw_frame_velocity(quat: np.ndarray, lin_vel_w: np.ndarray) -> np.ndarray:
    """월드 좌표 속도를 로봇의 yaw 정렬 좌표로 옮깁니다."""
    return quat_apply_inverse(yaw_quat(quat), lin_vel_w)


def l2_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.sum(np.square(x), axis=axis)


def clamp_norm(x: np.ndarray, max_norm: float, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    scale = np.minimum(1.0, max_norm / np.clip(norm, 1e-9, None))
    return x * scale


def cosine_similarity(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(a, axis=axis) * np.linalg.norm(b, axis=axis)
    return np.sum(a * b, axis=axis) / np.clip(denom, 1e-9, None)
