"""과제 전용 보상·종료 항목.

Isaac Lab의 ``mdp`` 함수와 같은 규칙을 따릅니다. 환경, 그리고 ``SceneEntityCfg``로
장면 요소를 받아 배치 텐서를 돌려주고, 보상은 지수 커널 모양으로 만듭니다.

    RewTerm(func=object_at_goal_exp, weight=2.0, params={"goal_xy": (0.55, 0.0)})
    DoneTerm(func=object_at_goal, params={"goal_xy": (0.55, 0.0), "tolerance": 0.04})
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg


def _goal_tensor(env, goal_xy: tuple[float, float]) -> torch.Tensor:
    return torch.tensor(goal_xy, dtype=torch.float32, device=env.device)


def object_at_goal_exp(
    env,
    goal_xy: tuple[float, float] = (0.55, 0.0),
    std: float = 0.05,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """큐브의 평면 위치가 목표 지점에 가까울수록 1에 가까운 보상을 줍니다."""
    obj = env.scene[object_cfg.name]
    delta = obj.data.root_pos_w[:, :2] - _goal_tensor(env, goal_xy)
    return torch.exp(-torch.sum(delta * delta, dim=-1) / (std * std))


def object_at_goal(
    env,
    goal_xy: tuple[float, float] = (0.55, 0.0),
    tolerance: float = 0.04,
    max_height: float = 0.08,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """큐브가 목표 지점 반경 안, 목표 높이 아래에 있으면 종료합니다."""
    obj = env.scene[object_cfg.name]
    delta = obj.data.root_pos_w[:, :2] - _goal_tensor(env, goal_xy)
    in_xy = torch.linalg.norm(delta, dim=-1) < tolerance
    low_enough = obj.data.root_pos_w[:, 2] < max_height
    return in_xy & low_enough
