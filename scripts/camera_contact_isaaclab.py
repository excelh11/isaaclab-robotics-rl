#!/usr/bin/env python3
"""G1 장면에 TiledCamera와 ContactSensor를 붙여 값을 저장합니다.

    ./isaaclab.sh -p scripts/camera_contact_isaaclab.py --headless --steps 200

서기 과제 환경을 그대로 띄운 뒤 몸통에 카메라를, 발에 접촉 센서를 달아 두고 무작위
행동을 가합니다. 프레임은 ``logs/sensors/frames.npy``, 접촉력은
``logs/sensors/contacts.npy``로 저장됩니다. 카메라 렌더링이 필요하므로 실행 인자에
``--enable_cameras``가 자동으로 붙습니다.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1 카메라·접촉 센서 값 수집")
parser.add_argument("--steps", type=int, default=200, help="스텝 수")
parser.add_argument("--num_envs", type=int, default=4, help="병렬 환경 수")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Isaac Lab 앱이 뜬 뒤에 나머지를 불러옵니다."""

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import sys  # noqa: E402

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import envs  # noqa: E402,F401
from envs.g1_stand_env import G1StandEnvCfg  # noqa: E402


def main() -> None:
    env_cfg = G1StandEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.env_spacing = 2.5
    env_cfg.episode_length_s = 5.0
    env_cfg.events.push_robot = None
    env_cfg.observations.policy.enable_corruption = False

    env_cfg.scene.torso_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link/camera",
        update_period=0.0,
        height=120,
        width=160,
        data_types=["rgb"],
        spawn=None,
    )
    env_cfg.scene.foot_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
        update_period=0.0,
        history_length=2,
        track_air_time=True,
    )

    env = gym.make("RLLab-G1-Stand-v0", cfg=env_cfg)
    env.reset()
    camera = env.unwrapped.scene["torso_camera"]
    contacts = env.unwrapped.scene["foot_contacts"]

    frames = []
    forces = []
    for step in range(args_cli.steps):
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        actions[:, :] = 0.05 * torch.sin(torch.tensor(step / 20.0))
        env.step(actions)
        if step % 10 == 0:
            frames.append(camera.data.output["rgb"][0].cpu().numpy())
            forces.append(contacts.data.net_forces_w[0].cpu().numpy())

    os.makedirs(os.path.join(ROOT, "logs", "sensors"), exist_ok=True)
    np.save(os.path.join(ROOT, "logs", "sensors", "frames.npy"), np.array(frames))
    np.save(os.path.join(ROOT, "logs", "sensors", "contacts.npy"), np.array(forces))
    print(f"[INFO] 프레임 {len(frames)}장, 접촉 기록 {len(forces)}개 저장")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
