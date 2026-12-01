"""Unitree G1 서기 과제.

Isaac Lab이 제공하는 G1 평지 속도 추종 과제(``G1FlatEnvCfg``)를 그대로 물려받아,
속도 명령을 0으로 고정하고 밀치기 이벤트를 되살린 변형입니다. 정책은 "제자리에 서서
넘어지지 않기"를 배우고, 보상 항목은 원래 과제의 것을 그대로 씁니다.

    from envs.g1_stand_env import G1StandEnvCfg
    cfg = G1StandEnvCfg()
"""

from __future__ import annotations

import isaaclab.envs.mdp as mdp
import isaaclab_tasks  # noqa: F401  (G1 과제 등록)
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg


@configclass
class G1StandEnvCfg(G1FlatEnvCfg):
    """G1을 평지에 세워 두고 밀치기를 견디게 하는 과제."""

    def __post_init__(self):
        super().__post_init__()

        # 명령을 0으로 고정해 "서 있기"만 남깁니다.
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        self.commands.base_velocity.resampling_time_range = (5.0, 5.0)

        # 서기 자세에서는 발이 계속 땅에 있으므로 발 공중 보상은 끕니다.
        self.rewards.feet_air_time = None
        self.rewards.track_ang_vel_z_exp.weight = 0.5

        # 에피소드를 길게 두고 그 사이에 여러 번 밀칩니다.
        self.episode_length_s = 20.0
        self.events.push_robot = EventTerm(
            func=mdp.push_robot,
            mode="interval",
            interval_range_s=(1.0, 2.5),
            params={
                "velocity_range": {"x": (-0.6, 0.6), "y": (-0.3, 0.3)},
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            },
        )

    def play(self) -> "G1StandEnvCfg":
        """재생용으로 환경 수를 줄이고 잡음을 끕니다."""
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        return self
