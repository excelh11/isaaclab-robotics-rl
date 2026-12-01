"""Unitree G1 보행 과제: 지형 난이도 커리큘럼과 도메인 랜덤화.

Isaac Lab의 G1 거친 지형 과제(``G1RoughEnvCfg``)를 물려받아, 전진 속도 명령 폭을
넓히고 발 공중 보상을 키운 뒤, 질량·마찰·밀치기 랜덤화를 다시 켭니다. 지형은
``TerrainGenerator``가 만든 격자에 난이도 커리큘럼을 붙인 상태로 실행됩니다.

    from envs.g1_velocity_env import G1VelocityEnvCfg
    cfg = G1VelocityEnvCfg()
"""

from __future__ import annotations

import isaaclab.envs.mdp as mdp
import isaaclab_tasks  # noqa: F401
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg


@configclass
class G1VelocityEnvCfg(G1RoughEnvCfg):
    """거친 지형에서 속도 명령을 따라 걷는 과제."""

    def __post_init__(self):
        super().__post_init__()

        # 명령 폭을 넓혀 앞뒤·옆·회전을 모두 배우게 합니다.
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 1.2)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.3, 0.3)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.8, 0.8)
        self.commands.base_velocity.ranges.heading = (-0.5, 0.5)

        # 발 공중 보상을 키워 걸음이 끌리지 않게 합니다.
        self.rewards.feet_air_time.weight = 0.6
        self.rewards.feet_air_time.params["threshold"] = 0.35

        # 몸통 질량과 지면 마찰을 에피소드마다 흔듭니다.
        self.events.add_base_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "mass_distribution_params": (-1.5, 2.5),
                "operation": "add",
            },
        )
        self.events.randomize_ground_friction = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "static_friction_range": (0.6, 1.2),
                "dynamic_friction_range": (0.5, 1.0),
                "restitution_range": (0.0, 0.1),
                "num_buckets": 64,
                "make_consistent": True,
            },
        )
        self.events.push_robot = EventTerm(
            func=mdp.push_robot,
            mode="interval",
            interval_range_s=(3.0, 6.0),
            params={
                "velocity_range": {"x": (-0.5, 0.5), "y": (-0.3, 0.3)},
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            },
        )

        # 지형 난이도 커리큘럼을 좁은 격자에 올립니다.
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 6
            self.scene.terrain.terrain_generator.num_cols = 6
            self.scene.terrain.terrain_generator.curriculum = True
        self.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)

    def play(self) -> "G1VelocityEnvCfg":
        """재생용 설정: 환경 수를 줄이고 랜덤화를 끕니다."""
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
        self.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        return self
