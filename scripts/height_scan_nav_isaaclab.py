#!/usr/bin/env python3
"""RayCaster 높이 스캔으로 장애물을 피해 목표까지 주행합니다.

    ./isaaclab.sh -p scripts/height_scan_nav_isaaclab.py --headless --steps 600

본체에 붙인 ``RayCaster``가 전방 2 m × 2 m 격자의 높이를 재고, 높은 칸이 가까우면
진행 방향을 틀어 피합니다. 스캔 격자와 주행 경로는 ``logs/nav/scan.npz``에 저장되어,
학습 없이도 센서 배치가 의도대로 동작하는지 확인할 수 있습니다.

360도 LiDAR로 넓힐 때는 같은 ``RayCasterCfg``에서 ``ray_alignment``를 ``"yaw"``로 두고
격자 대신 원형 패턴을 쓰면 됩니다. 여기서는 높이 격자만으로도 장애물 회피가 되는지
보는 것이 목적이라 격자 패턴을 씁니다.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="RayCaster 높이 스캔 주행")
parser.add_argument("--steps", type=int, default=600, help="주행 스텝 수")
parser.add_argument("--speed", type=float, default=0.8, help="전진 속도 (m/s)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Isaac Lab 앱이 뜬 뒤에 나머지를 불러옵니다."""

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import RayCasterCfg  # noqa: E402
from isaaclab.sensors.ray_caster.patterns import GridPatternCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@configclass
class NavSceneCfg(InteractiveSceneCfg):
    """바닥, 벽 네 개, 장애물 상자, 그리고 스캔을 붙인 이동체."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.85, 0.88, 0.95)),
    )

    wall_north = AssetBaseCfg(
        prim_path="/World/wall_north",
        spawn=sim_utils.CuboidCfg(size=(10.0, 0.2, 1.0), collision_props=sim_utils.CollisionPropertiesCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 5.0, 0.5)),
    )
    wall_south = AssetBaseCfg(
        prim_path="/World/wall_south",
        spawn=sim_utils.CuboidCfg(size=(10.0, 0.2, 1.0), collision_props=sim_utils.CollisionPropertiesCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -5.0, 0.5)),
    )
    box_a = AssetBaseCfg(
        prim_path="/World/box_a",
        spawn=sim_utils.CuboidCfg(size=(0.8, 0.8, 0.8), collision_props=sim_utils.CollisionPropertiesCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(1.6, 0.8, 0.4)),
    )
    box_b = AssetBaseCfg(
        prim_path="/World/box_b",
        spawn=sim_utils.CuboidCfg(size=(0.8, 0.8, 0.8), collision_props=sim_utils.CollisionPropertiesCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.2, -1.4, 0.4)),
    )
    box_c = AssetBaseCfg(
        prim_path="/World/box_c",
        spawn=sim_utils.CuboidCfg(size=(0.8, 0.8, 0.8), collision_props=sim_utils.CollisionPropertiesCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.4, -2.0, 0.4)),
    )

    robot = RigidObjectCfg(
        prim_path="/World/Env/robot",
        spawn=sim_utils.CylinderCfg(
            radius=0.25,
            height=0.4,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=8.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-3.5, 0.0, 0.2)),
    )

    height_scanner = RayCasterCfg(
        prim_path="/World/Env/robot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.6, 0.0, 0.6)),
        ray_alignment="yaw",
        pattern_cfg=GridPatternCfg(resolution=0.1, size=(2.0, 2.0)),
        mesh_prim_paths=["/World/ground", "/World/box_a", "/World/box_b", "/World/box_c"],
        max_distance=2.0,
        update_period=0.0,
    )


def main() -> None:
    sim = SimulationContext(SimulationCfg(dt=0.02, device=args_cli.device or "cuda:0"))
    sim.set_camera_view(eye=[-5.0, -6.0, 5.0], target=[0.0, 0.0, 0.5])
    scene = InteractiveScene(NavSceneCfg(num_envs=1, env_spacing=20.0))
    sim.reset()

    robot = scene["robot"]
    scanner = scene["height_scanner"]
    goal = np.array([3.6, 0.6])
    pose = np.array([-3.5, 0.0, 0.0])
    path = []
    scans = []

    for step in range(args_cli.steps):
        heights = scanner.data.ray_hits_w[..., 2].clone().cpu().numpy().reshape(-1)
        grid = heights.reshape(1, 20, 20)[0]
        scans.append(grid.copy())
        front = grid[:, 10:]
        blocked = float(np.nanmax(np.nan_to_num(front, nan=0.0)) > 0.25)

        delta = goal - pose[:2]
        bearing = float(np.arctan2(delta[1], delta[0]) - pose[2])
        turn = np.clip(1.8 * bearing, -1.2, 1.2)
        if blocked:
            turn = 1.2 if bearing >= 0.0 else -1.2
        pose[2] += turn * 0.02
        speed = 0.0 if blocked and abs(bearing) > 1.0 else args_cli.speed * (0.4 if blocked else 1.0)
        pose[0] += speed * np.cos(pose[2]) * 0.02
        pose[1] += speed * np.sin(pose[2]) * 0.02
        path.append(pose.copy())

        robot.write_root_pose_to_sim(
            torch_tensor(pose, sim.device), torch_zero(sim.device)
        )
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

        if np.linalg.norm(goal - pose[:2]) < 0.3:
            print(f"[INFO] 목표 도달: {step} 스텝, 위치 {pose}")
            break

    os.makedirs(os.path.join(ROOT, "logs", "nav"), exist_ok=True)
    output = os.path.join(ROOT, "logs", "nav", "scan.npz")
    np.savez_compressed(output, scans=np.array(scans), path=np.array(path), goal=goal)
    print(f"[INFO] 스캔과 경로 저장: {output}")


def torch_tensor(pose: np.ndarray, device):
    import torch

    quat = quat_from_euler_xyz(
        torch.tensor([0.0], device=device), torch.tensor([0.0], device=device), torch.tensor([pose[2]], device=device)
    )
    position = torch.tensor([[pose[0], pose[1], 0.2]], dtype=torch.float32, device=device)
    return torch.cat([position, quat], dim=-1)


def torch_zero(device):
    import torch

    return torch.zeros((1, 6), device=device)


if __name__ == "__main__":
    main()
    simulation_app.close()
