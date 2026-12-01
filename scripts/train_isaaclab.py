#!/usr/bin/env python3
"""Isaac Lab + rsl_rl로 등록된 과제를 학습합니다.

    ./isaaclab.sh -p scripts/train_isaaclab.py --task RLLab-G1-Stand-v0 --num_envs 4096 --headless

이 스크립트는 Isaac Lab이 설치된 GPU 워크스테이션에서 실행합니다. 환경 설정과
에이전트 설정은 ``envs/``·``configs/agents/``의 등록 진입점에서 가져오고, 학습 기록과
체크포인트는 Isaac Lab rsl_rl 관례대로 ``logs/rsl_rl/<실험 이름>/<시각>/`` 아래에
쌓입니다.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Isaac Lab 과제를 rsl_rl PPO로 학습합니다.")
parser.add_argument("--task", type=str, required=True, help="등록된 과제 ID")
parser.add_argument("--num_envs", type=int, default=None, help="병렬 환경 수")
parser.add_argument("--max_iterations", type=int, default=None, help="학습 반복 수")
parser.add_argument("--seed", type=int, default=None, help="난수 시드")
parser.add_argument("--run_name", type=str, default="", help="실행 이름")
parser.add_argument("--resume", action="store_true", default=False, help="마지막 체크포인트에서 이어 학습")
AppLauncher.add_app_launcher_args(parser)
args_cli, _unknown = parser.parse_known_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Isaac Lab 앱이 뜬 뒤에 나머지를 불러옵니다."""

import gymnasium as gym  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.utils.dict import print_dict  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import envs  # noqa: E402,F401  (과제 등록)
from envs.registry import TASKS  # noqa: E402


def load_entry_point(path: str):
    module_name, attribute = path.split(":")
    module = importlib.import_module(module_name)
    return getattr(module, attribute)


def main() -> None:
    if args_cli.task not in TASKS:
        raise SystemExit(f"등록되지 않은 과제입니다: {args_cli.task}\n사용 가능: {', '.join(TASKS)}")

    env_cfg_cls = load_entry_point(TASKS[args_cli.task]["env_cfg_entry_point"])
    agent_cfg_cls = load_entry_point(TASKS[args_cli.task]["rsl_rl_cfg_entry_point"])
    env_cfg: ManagerBasedRLEnvCfg = env_cfg_cls()
    agent_cfg = agent_cfg_cls()

    env_cfg.scene.num_envs = args_cli.num_envs or env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device
    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    env_cfg.seed = agent_cfg.seed

    log_dir = os.path.join(ROOT, "logs", "rsl_rl", agent_cfg.experiment_name, time.strftime("%Y%m%d_%H%M%S"))
    if args_cli.run_name:
        log_dir = f"{log_dir}_{args_cli.run_name}"
    os.makedirs(log_dir, exist_ok=True)
    env_cfg.log_dir = log_dir

    print(f"[INFO] 과제: {args_cli.task} | 환경 {env_cfg.scene.num_envs}개 | 반복 {agent_cfg.max_iterations}")
    print_dict(env_cfg.to_dict(), nesting=0)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if args_cli.resume:
        runner.load(os.path.join(log_dir, "model_latest.pt"))

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    print(f"[INFO] 학습 기록: {log_dir}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
