#!/usr/bin/env python3
"""학습한 체크포인트로 정책을 재생하고, 필요하면 영상으로 남깁니다.

    ./isaaclab.sh -p scripts/play_isaaclab.py --task RLLab-G1-Stand-v0 --checkpoint logs/rsl_rl/rllab_g1_stand/<시각>/model_299.pt --num_envs 32
    ./isaaclab.sh -p scripts/play_isaaclab.py --task RLLab-G1-Stand-v0 --checkpoint <경로> --video --video_length 300 --headless

Isaac Lab이 설치된 GPU 워크스테이션에서 실행합니다. 영상을 남기려면 ``--video``를
붙이며, 이때는 카메라 렌더링이 켜집니다.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="학습한 rsl_rl 정책을 재생합니다.")
parser.add_argument("--task", type=str, required=True, help="등록된 과제 ID")
parser.add_argument("--checkpoint", type=str, required=True, help="체크포인트 파일 경로")
parser.add_argument("--num_envs", type=int, default=16, help="병렬 환경 수")
parser.add_argument("--video", action="store_true", default=False, help="영상 녹화")
parser.add_argument("--video_length", type=int, default=300, help="녹화 스텝 수")
parser.add_argument("--real-time", action="store_true", default=False, help="시뮬레이션 스텝 간격에 맞춰 재생")
AppLauncher.add_app_launcher_args(parser)
args_cli, _unknown = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Isaac Lab 앱이 뜬 뒤에 나머지를 불러옵니다."""

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import envs  # noqa: E402,F401
from envs.registry import TASKS  # noqa: E402


def load_entry_point(path: str):
    module_name, attribute = path.split(":")
    return getattr(importlib.import_module(module_name), attribute)


def main() -> None:
    if args_cli.task not in TASKS:
        raise SystemExit(f"등록되지 않은 과제입니다: {args_cli.task}")
    env_cfg = load_entry_point(TASKS[args_cli.task]["env_cfg_entry_point"])()
    agent_cfg = load_entry_point(TASKS[args_cli.task]["rsl_rl_cfg_entry_point"])()
    if hasattr(env_cfg, "play"):
        env_cfg = env_cfg.play()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.video:
        video_folder = os.path.join(os.path.dirname(args_cli.checkpoint), "videos")
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=video_folder,
            step_trigger=lambda step: step == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    policy_nn = runner.alg.policy
    normalizer = getattr(policy_nn, "actor_obs_normalizer", None)
    export_dir = os.path.join(os.path.dirname(args_cli.checkpoint), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.onnx")
    print(f"[INFO] 정책 내보내기: {export_dir}")

    obs = env.get_observations()
    step_dt = env.unwrapped.step_dt
    steps = 0
    while simulation_app.is_running():
        start = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)
        steps += 1
        if args_cli.video and steps >= args_cli.video_length:
            break
        if args_cli.real_time:
            remaining = step_dt - (time.time() - start)
            if remaining > 0:
                time.sleep(remaining)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
