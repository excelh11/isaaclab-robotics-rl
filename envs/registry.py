"""Isaac Lab 과제 등록.

``gym.register``로 환경 ID와 두 진입점(환경 설정·에이전트 설정)을 묶습니다. Isaac Lab의
정식 과제 등록과 같은 형식이며, 학습 스크립트는 ``gym.make("RLLab-G1-Stand-v0")``처럼
ID만 주고 실행합니다.

    import envs  # 등록 실행
    env = gym.make("RLLab-G1-Stand-v0", cfg=env_cfg)
"""

from __future__ import annotations

import gymnasium as gym

TASKS = {
    "RLLab-G1-Stand-v0": {
        "env_cfg_entry_point": "envs.g1_stand_env:G1StandEnvCfg",
        "rsl_rl_cfg_entry_point": "configs.agents.g1_ppo:G1StandPPORunnerCfg",
    },
    "RLLab-G1-Velocity-v0": {
        "env_cfg_entry_point": "envs.g1_velocity_env:G1VelocityEnvCfg",
        "rsl_rl_cfg_entry_point": "configs.agents.g1_ppo:G1VelocityPPORunnerCfg",
    },
    "RLLab-Franka-PickPlace-v0": {
        "env_cfg_entry_point": "envs.franka_pick_place_env:FrankaPickPlaceEnvCfg",
        "rsl_rl_cfg_entry_point": "configs.agents.franka_ppo:FrankaPPORunnerCfg",
    },
}


def register_tasks() -> None:
    for task_id, kwargs in TASKS.items():
        try:
            gym.register(id=task_id, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs=kwargs)
        except gym.error.Error:
            # 이미 등록된 경우(같은 프로세스에서 두 번 import)는 넘어갑니다.
            pass


register_tasks()
