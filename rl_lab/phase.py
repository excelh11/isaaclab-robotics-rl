"""보행 위상(phase) 신호와 참조 관절 자세.

보행 강화학습에서는 걷기 주기의 어느 지점에 있는지를 sin/cos 두 값으로 관측에
넣습니다. 두 값은 크기가 1인 원 위를 도는 좌표라 주기 경계에서 값이 튀지 않고,
좌우 다리에 180도 위상차를 주면 교대 보행이 됩니다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GaitPhase:
    period_s: float = 0.8
    offset: float = 0.0

    def signal(self, time_s: np.ndarray) -> np.ndarray:
        """``time_s``에 해당하는 (sin, cos) 두 값을 ``(N, 2)``로 돌려줍니다."""
        angle = 2.0 * np.pi * (np.asarray(time_s, dtype=np.float64) / self.period_s) + self.offset
        return np.stack([np.sin(angle), np.cos(angle)], axis=-1)

    def stance_indicator(self, time_s: np.ndarray) -> np.ndarray:
        """sin 값이 양수인 구간을 접지(stance) 구간으로 봅니다."""
        return self.signal(time_s)[:, 0] > 0.0


def stepping_reference(phase: np.ndarray, amplitude: float, knee_gain: float = 1.6) -> tuple[np.ndarray, np.ndarray]:
    """위상에서 좌우 다리의 참조 관절각을 만듭니다.

    반환값은 (왼다리, 오른다리) 각각 ``hip``·``knee`` 두 관절입니다. 오른다리는
    왼다리보다 반주기 늦게 움직여 교대 보행이 되고, 무릎은 엉덩이보다 크게 굽혀
    발이 지면에 끌리지 않게 합니다.
    """
    phase = np.asarray(phase, dtype=np.float64)
    left = np.stack([amplitude * phase[:, 0], knee_gain * amplitude * np.maximum(-phase[:, 1], 0.0)], axis=-1)
    right = np.stack([amplitude * -phase[:, 0], knee_gain * amplitude * np.maximum(phase[:, 1], 0.0)], axis=-1)
    return left, right


def phase_tracking_error(phase: np.ndarray, contact_left: np.ndarray, contact_right: np.ndarray) -> np.ndarray:
    """위상이 기대하는 접지와 실제 접지가 어긋난 환경 수를 셉니다."""
    expected_left = phase[:, 0] > 0.0
    expected_right = phase[:, 0] <= 0.0
    return (expected_left != contact_left).astype(np.float64) + (expected_right != contact_right).astype(np.float64)
