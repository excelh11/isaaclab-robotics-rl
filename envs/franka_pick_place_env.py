"""Franka 파지·적재 과제 (미분 역기구학 행동).

Isaac Lab의 큐브 들어올리기 과제(``FrankaCubeLiftEnvCfg``)를 물려받아, 행동은 이미
``DifferentialInverseKinematicsActionCfg``(상대 자세, 감쇠 최소자승)로 두고 목표 지점
보상과 성공 종료를 더했습니다. 정책은 큐브를 집어 정해진 자리로 옮기면 에피소드가
성공으로 끝납니다.

    from envs.franka_pick_place_env import FrankaPickPlaceEnvCfg
    cfg = FrankaPickPlaceEnvCfg()
"""

from __future__ import annotations

import isaaclab_tasks  # noqa: F401
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.manipulation.lift.config.franka.ik_rel_env_cfg import FrankaCubeLiftEnvCfg

from .rewards import object_at_goal, object_at_goal_exp

GOAL_XY = (0.55, 0.0)


@configclass
class FrankaPickPlaceEnvCfg(FrankaCubeLiftEnvCfg):
    """큐브를 집어 목표 지점에 놓는 과제."""

    def __post_init__(self):
        super().__post_init__()

        # 에피소드를 조금 길게 두어 이동과 놓기를 함께 배우게 합니다.
        self.episode_length_s = 8.0

        # 목표 지점 보상과 성공 종료를 더합니다.
        self.rewards.object_at_goal = RewTerm(
            func=object_at_goal_exp, weight=2.0, params={"goal_xy": GOAL_XY, "std": 0.05}
        )
        self.terminations.goal_reached = DoneTerm(
            func=object_at_goal, params={"goal_xy": GOAL_XY, "tolerance": 0.04, "max_height": 0.08}
        )

        # 큐브 위치를 넓게 흔들어 다양한 파지 자리를 경험하게 합니다.
        self.events.reset_object_position.params["pose_range"] = {
            "x": (-0.08, 0.08),
            "y": (-0.15, 0.15),
            "yaw": (-3.14, 3.14),
        }

    def play(self) -> "FrankaPickPlaceEnvCfg":
        """재생용 설정: 환경 수를 줄이고 관측 잡음을 끕니다."""
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        return self
