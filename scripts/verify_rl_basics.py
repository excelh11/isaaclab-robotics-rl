#!/usr/bin/env python3
"""CPU에서 실제로 돌려 수치를 남기는 검증 스크립트.

    python scripts/verify_rl_basics.py

MuJoCo 장면에서 PPO 학습, 역기구학 파지·적재, 휴머노이드 서기, LiDAR 회피 주행,
지형 생성, 도메인 랜덤화를 차례로 돌리고, 결과를 ``reports/verify_rl_basics.json``과
``docs/`` 그림으로 남깁니다. GPU 워크스테이션에서 쓰는 설정과 같은 이름의
하이퍼파라미터·보상 항목을 쓰므로, 여기서 확인한 계산이 그대로 Isaac Lab 구성에
대응합니다.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

# 화면이 없는 환경에서도 카메라 프레임을 렌더하도록 MuJoCo 백엔드를 먼저 정합니다.
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_lab import mathx  # noqa: E402
from rl_lab.envs import (  # noqa: E402
    ArmPickPlace,
    ArmReachEnv,
    BipedStandEnv,
    CartPoleEnv,
    LidarNavEnv,
    SectorPolicy,
    ScriptedBalanceConfig,
    ScriptedBalancePolicy,
)
from rl_lab.envs.arm_reach import JOINT_NAMES  # noqa: E402
from rl_lab.ik import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from rl_lab.phase import GaitPhase  # noqa: E402
from rl_lab.ppo import PPOConfig, Runner  # noqa: E402
from rl_lab.randomization import DomainRandomizationCfg, RandomizationCurriculum  # noqa: E402
from rl_lab.terrain import SubTerrainCfg, TerrainGenerator, TerrainGeneratorCfg, TerrainImporter  # noqa: E402

REPORT_PATH = ROOT / "reports" / "verify_rl_basics.json"
DOCS = ROOT / "docs"


def section(title: str) -> None:
    print()
    print(("=" * 72))
    print(title)
    print(("=" * 72))


def train_cart_pole() -> dict:
    section("[1] PPO로 막대 균형 학습 (MuJoCo cart-pole)")
    cfg = PPOConfig(
        num_steps_per_env=24,
        num_learning_epochs=4,
        num_mini_batches=4,
        learning_rate=3.0e-3,
        gamma=0.99,
        lam=0.95,
        clip_param=0.2,
        entropy_coef=0.005,
        desired_kl=0.01,
    )
    env = CartPoleEnv(num_envs=64, seed=0, max_episode_steps=500)
    runner = Runner(env, cfg, seed=1, log_every=20)
    started = time.time()
    history = runner.learn(80)
    elapsed = time.time() - started
    evaluation = runner.evaluate(episodes=10, deterministic=True, seed=99)
    print(f"  학습 후 평가: {evaluation}")
    return {
        "iterations": 80,
        "num_envs": 64,
        "steps_per_iteration": 64 * 24,
        "elapsed_s": round(elapsed, 2),
        "initial_episode_length": round(float(history[0]["mean_episode_length"]), 1),
        "final_episode_length": round(float(history[-1]["mean_episode_length"]), 1),
        "initial_episode_return": round(float(np.nanmean([h["mean_episode_return"] for h in history[:5]])), 3),
        "final_episode_return": round(float(np.nanmean([h["mean_episode_return"] for h in history[-5:]])), 3),
        "policy_parameters": runner.ppo.num_parameters,
        "evaluation": {k: round(float(v), 3) for k, v in evaluation.items()},
        "history": [
            {
                "iteration": int(h["iteration"]),
                "mean_reward": round(float(h["mean_reward"]), 5),
                "mean_episode_return": None if np.isnan(h["mean_episode_return"]) else round(float(h["mean_episode_return"]), 3),
                "mean_episode_length": None if np.isnan(h["mean_episode_length"]) else round(float(h["mean_episode_length"]), 1),
                "kl": round(float(h["kl"]), 5),
            }
            for h in history
        ],
    }


def train_arm_reach() -> dict:
    section("[2] PPO로 손끝 목표 추종 학습 (3축 팔)")
    cfg = PPOConfig(
        num_steps_per_env=32,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-3,
        entropy_coef=0.0005,
        init_noise_std=0.3,
        desired_kl=0.01,
    )
    env = ArmReachEnv(num_envs=64, seed=0, max_episode_steps=100)
    runner = Runner(env, cfg, seed=1, log_every=50)
    started = time.time()
    history = runner.learn(220)
    elapsed = time.time() - started
    evaluation = runner.evaluate(episodes=30, deterministic=True, seed=99)
    print(f"  학습 후 평가: {evaluation}")
    return {
        "iterations": 220,
        "num_envs": 64,
        "elapsed_s": round(elapsed, 2),
        "policy_parameters": runner.ppo.num_parameters,
        "noise_std": [round(float(v), 3) for v in runner.ppo.policy.std],
        "initial_goal_error_mm": None,
        "evaluation": {k: round(float(v), 3) for k, v in evaluation.items()},
        "history": [
            {
                "iteration": int(h["iteration"]),
                "mean_reward": round(float(h["mean_reward"]), 5),
                "mean_episode_return": None if np.isnan(h["mean_episode_return"]) else round(float(h["mean_episode_return"]), 3),
                "kl": round(float(h["kl"]), 5),
            }
            for h in history
        ],
    }


def evaluate_baseline_arm() -> dict:
    section("[3] 학습 전 기준선 (손끝 오차)")
    env = ArmReachEnv(num_envs=32, seed=0, max_episode_steps=1)
    env.reset(seed=42)
    error = env.tcp_goal_error() * 1000.0
    print(f"  초기 손끝-목표 거리 평균 {error.mean():.1f} mm (최대 {error.max():.1f} mm)")
    return {
        "mean_goal_error_mm": round(float(error.mean()), 1),
        "max_goal_error_mm": round(float(error.max()), 1),
        "num_envs": int(error.size),
    }


def pick_and_place() -> dict:
    section("[4] 미분 역기구학 파지(Pick) → 적재(Place)")
    results = []
    for cube_x in (0.30, 0.34, 0.38, 0.42, 0.36):
        runner = ArmPickPlace(seed=0)
        runner.rng = np.random.default_rng(11)
        result = runner.run_episode(cube_x=cube_x)
        print(
            f"  큐브 x={cube_x:.2f} | 성공 {result.success} | 트레이 오차 {result.tray_offset_mm:.1f} mm "
            f"| 최대 추종 오차 {result.final_error_mm:.1f} mm | IK 반복 {result.ik_iterations}"
        )
        results.append(
            {
                "cube_x": cube_x,
                "success": result.success,
                "grasped": result.grasped,
                "tray_offset_mm": round(result.tray_offset_mm, 2),
                "tracking_error_mm": round(result.final_error_mm, 2),
                "cube_position": [round(v, 4) for v in result.cube_position],
                "physics_steps": result.steps,
                "ik_iterations": result.ik_iterations,
            }
        )
    return {
        "episodes": results,
        "success_count": sum(1 for item in results if item["success"]),
        "mean_tray_offset_mm": round(float(np.mean([item["tray_offset_mm"] for item in results])), 2),
        "mean_tracking_error_mm": round(float(np.mean([item["tracking_error_mm"] for item in results])), 2),
    }


def ik_only() -> dict:
    section("[5] 역기구학 단독 수렴 검사 (감쇠 최소자승)")
    import mujoco

    runner = ArmPickPlace(seed=0)
    rng = np.random.default_rng(3)
    residuals = []
    tracking = []
    for _ in range(10):
        target = np.array([rng.uniform(0.28, 0.5), 0.0, rng.uniform(0.16, 0.45)])
        q = runner.solve(target)
        residuals.append(float(np.linalg.norm(runner.ik_data.site_xpos[runner.tcp_site] - target)))
        runner.data.ctrl[:3] = np.clip(q, -2.6, 2.6)
        for _ in range(300):
            mujoco.mj_step(runner.model, runner.data)
        tracking.append(float(np.linalg.norm(runner.tcp_pos() - target)))
    print(f"  목표 10개 | 해 잔차 {np.mean(residuals):.2e} m | 실제 팔 추종 오차 {np.mean(tracking)*1000:.2f} mm")
    return {
        "targets": 10,
        "solver_residual_m": float(f"{float(np.mean(residuals)):.2e}"),
        "solver_residual_max_m": float(f"{float(np.max(residuals)):.2e}"),
        "arm_tracking_error_mm": round(float(np.mean(tracking)) * 1000, 3),
        "arm_tracking_error_max_mm": round(float(np.max(tracking)) * 1000, 3),
        "lambda_val": 0.02,
        "iterations_per_target": 80,
    }


def biped_stand() -> dict:
    section("[6] 휴머노이드 서기: 밀치기 생존율")
    output = {}
    for push in (0.6, 0.8):
        survived = 0
        total = 0
        tilts = []
        for seed in (2, 5, 11, 17):
            env = BipedStandEnv(num_envs=8, seed=0, max_episode_steps=1000, push_interval_s=(1.0, 2.5))
            env.event_manager.terms["push_robot"].params["velocity_range"] = {"x": (-push, push)}
            policy = ScriptedBalancePolicy()
            obs = env.reset(seed=seed)
            for _ in range(1000):
                obs, _, _, _ = env.step(policy.act(obs))
            survived += sum(1 for length in env.completed_lengths if length >= 1000)
            total += len(env.completed_lengths)
            tilts.append(float(np.degrees(np.arccos(np.clip(-obs[:, 2], -1.0, 1.0))).mean()))
        print(f"  밀치기 ±{push:.1f} m/s | 1000 스텝 생존 {survived}/{total} | 평균 기울기 {np.mean(tilts):.2f}도")
        output[f"push_{push}"] = {
            "survived": survived,
            "total": total,
            "survival_rate": round(survived / total, 3),
            "mean_tilt_deg": round(float(np.mean(tilts)), 2),
        }
    return output


def phase_contact() -> dict:
    section("[7] 보행 위상과 접지력 분배")
    env = BipedStandEnv(num_envs=4, seed=0, max_episode_steps=600, push_interval_s=(99.0, 100.0))
    policy = ScriptedBalancePolicy(ScriptedBalanceConfig(knee_phase_gain=0.12))
    obs = env.reset(seed=3)
    phases = []
    differences = []
    for step in range(600):
        obs, _, _, _ = env.step(policy.act(obs))
        if step > 100:
            phases.append(float(np.mean(obs[:, -2])))
            differences.append(float(np.mean(env.contact_force("left_foot")[:, 2] - env.contact_force("right_foot")[:, 2])))
    correlation = float(np.corrcoef(phases, differences)[0, 1])
    generator = GaitPhase(period_s=1.0)
    unit = float(np.max(np.abs(np.sum(generator.signal(np.linspace(0.0, 3.0, 200)) ** 2, axis=-1) - 1.0)))
    print(f"  위상-접지력 차이 상관계수 {correlation:.3f} | 위상 신호 크기 오차 {unit:.2e}")
    return {
        "phase_contact_correlation": round(correlation, 3),
        "phase_signal_norm_error": float(f"{unit:.2e}"),
        "knee_phase_gain": 0.12,
        "samples": len(phases),
        "mean_height_m": round(float(env.base_pos_w[:, 2].mean()), 4),
    }


def lidar_navigation() -> dict:
    section("[8] LiDAR 회피 주행")
    env = LidarNavEnv(num_envs=4, seed=0, max_episode_steps=900, speed_limit=0.6)
    policy = SectorPolicy(cruise=0.5)
    records = []
    for _ in range(20):
        policy.reset()
        env._reset_env(0)
        obs = env._observe_all()
        steps = 0
        for _ in range(900):
            action = policy.act(obs)[0]
            env._apply_action(0, action)
            steps += 1
            obs = env._observe_all()
            if env._terminated_all()[0]:
                break
        records.append(
            {
                "success": bool(env.reached[0]),
                "collision": bool(env.collided[0]),
                "steps": steps,
                "min_range": round(float(env.min_range[0]), 3),
                "goal_distance": round(float(env.goal_dist[0]), 3),
            }
        )
    success = sum(1 for item in records if item["success"])
    collisions = sum(1 for item in records if item["collision"])
    mean_steps = float(np.mean([item["steps"] for item in records if item["success"]])) if success else float("nan")
    print(f"  목표 도달 {success}/20 | 충돌 {collisions}/20 | 성공 평균 {mean_steps:.0f} 스텝")
    return {
        "episodes": records,
        "success": success,
        "collisions": collisions,
        "mean_steps_on_success": round(mean_steps, 1),
        "num_rays": env.num_rays,
        "num_sectors": env.num_sectors,
        "max_range": env.max_range,
    }


def terrain_report() -> dict:
    section("[9] 지형 생성과 난이도 커리큘럼")
    cfg = TerrainGeneratorCfg(
        seed=7,
        curriculum=True,
        size=(8.0, 8.0),
        num_rows=8,
        num_cols=4,
        horizontal_scale=0.1,
        sub_terrains={
            "flat": SubTerrainCfg(kind="flat"),
            "slope": SubTerrainCfg(kind="pyramid_slope", max_height=0.6, max_slope_deg=25.0),
            "rough": SubTerrainCfg(kind="random_rough", max_height=0.12),
            "stairs": SubTerrainCfg(kind="pyramid_stairs", max_height=0.35, step_height=0.05, step_width=0.3),
        },
    )
    grid = TerrainGenerator(cfg).generate()
    rows = []
    for row in range(cfg.num_rows):
        metrics = grid.metrics[row * cfg.num_cols : (row + 1) * cfg.num_cols]
        rows.append(
            {
                "level": row,
                "difficulty": round(float(metrics[0]["difficulty"]), 3),
                "max_slope_deg": round(float(max(item["max_slope_deg"] for item in metrics)), 2),
                "max_height_m": round(float(max(item["max_height"] for item in metrics)), 3),
                "roughness_std": round(float(max(item["roughness_std"] for item in metrics)), 4),
                "kinds": sorted({item["kind"] for item in metrics}),
            }
        )
    importer = TerrainImporter(grid, num_envs=16, rng=np.random.default_rng(0), max_init_level=0)
    levels_before = importer.terrain_levels.copy()
    importer.update_terrain_levels(np.arange(16), np.ones(16, dtype=bool), np.zeros(16, dtype=bool))
    levels_after = importer.terrain_levels.copy()
    print(f"  격자 {grid.heights.shape} | 난이도 {rows[0]['difficulty']} → {rows[-1]['difficulty']}")
    print(f"  경사 최대 {max(r['max_slope_deg'] for r in rows):.2f}도 | 커리큘럼 이동 {levels_before[:4]} → {levels_after[:4]}")
    return {
        "grid_shape": list(grid.heights.shape),
        "cell_size_m": list(cfg.size),
        "rows": rows,
        "curriculum_move_up": bool(np.all(levels_after == np.minimum(levels_before + 1, cfg.num_rows - 1))),
        "env_origin_shift_m": round(float(np.linalg.norm(importer.env_origins[0] - grid.origins[0, importer.terrain_types[0]])), 3),
    }


def randomization_report() -> dict:
    section("[10] 도메인 랜덤화 표본과 폭 확장")
    cfg = DomainRandomizationCfg()
    sample = cfg.sample(np.random.default_rng(0), size=2000)
    curriculum = RandomizationCurriculum(cfg, start_iteration=20, full_iteration=120)
    scales = [curriculum.update(iteration) for iteration in (0, 20, 70, 120, 160)]
    widths = [round(cfg.mass_scale.scaled(scale)[1] - cfg.mass_scale.scaled(scale)[0], 4) for scale in scales]
    summary = {
        "mass_scale": [round(float(sample["mass_scale"].min()), 3), round(float(sample["mass_scale"].max()), 3)],
        "mass_mean": round(float(sample["mass_scale"].mean()), 4),
        "friction": [round(float(sample["ground_friction"].min()), 3), round(float(sample["ground_friction"].max()), 3)],
        "push_velocity": [round(float(sample["push_velocity"].min()), 3), round(float(sample["push_velocity"].max()), 3)],
        "push_interval_s": [
            round(float(sample["push_interval_s"].min()), 3),
            round(float(sample["push_interval_s"].max()), 3),
        ],
        "scales": scales,
        "mass_range_width": widths,
    }
    print(f"  질량 배율 {summary['mass_scale']} 평균 {summary['mass_mean']} | 마찰 {summary['friction']}")
    print(f"  랜덤화 폭: {widths}")
    return summary


def sensor_preview() -> dict:
    section("[11] 카메라·접촉 센서 값")
    import mujoco

    from scripts.render_frames import render_arm_scene

    info = render_arm_scene(DOCS / "sensor_preview.png")
    print(f"  렌더 {info['width']}x{info['height']} | 평균 밝기 {info['mean']:.1f} | 표준편차 {info['std']:.1f}")
    env = BipedStandEnv(num_envs=2, seed=0, max_episode_steps=120, push_interval_s=(99, 100))
    policy = ScriptedBalancePolicy()
    obs = env.reset(seed=13)
    for _ in range(100):
        obs, _, _, _ = env.step(policy.act(obs))
    forces = {
        "left_foot": round(float(env.contact_force("left_foot")[:, 2].mean()), 2),
        "right_foot": round(float(env.contact_force("right_foot")[:, 2].mean()), 2),
    }
    print(f"  접촉력 평균 {forces}")
    return {"render": info, "contact_force_n": forces}


def plot_curves(cart: dict, arm: dict) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    fm.fontManager.addfont("/usr/share/fonts/pickle-hwp/NotoSansCJKkr-Regular.otf")
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    cart_history = cart["history"]
    arm_history = arm["history"]
    axes[0].plot([h["iteration"] for h in cart_history], [h["mean_episode_length"] or 0 for h in cart_history], color="#1f3a5f")
    axes[0].set_title("카트-폴: 평균 에피소드 길이")
    axes[0].set_xlabel("PPO 반복")
    axes[0].set_ylabel("스텝 (최대 500)")
    axes[0].grid(alpha=0.3)
    axes[0].axhline(500, color="#b05a20", linestyle="--", linewidth=1.0)
    axes[1].plot([h["iteration"] for h in arm_history], [h["mean_reward"] for h in arm_history], color="#2b6b4f")
    axes[1].set_title("3축 팔: 스텝당 평균 보상")
    axes[1].set_xlabel("PPO 반복")
    axes[1].set_ylabel("보상")
    axes[1].grid(alpha=0.3)
    figure.tight_layout()
    path = DOCS / "training_curves.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return str(path)


def main() -> int:
    DOCS.mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    print("CPU 검증: MuJoCo + numpy PPO")
    baseline = evaluate_baseline_arm()
    cart = train_cart_pole()
    gc.collect()
    arm = train_arm_reach()
    gc.collect()
    arm["baseline"] = baseline
    gc.collect()
    report = {
        "cart_pole": cart,
        "arm_reach": arm,
        "pick_place": pick_and_place(),
        "ik_solver": ik_only(),
        "biped_stand": biped_stand(),
        "phase_contact": phase_contact(),
        "lidar_navigation": lidar_navigation(),
        "terrain": terrain_report(),
        "randomization": randomization_report(),
        "sensors": sensor_preview(),
    }
    curve_path = plot_curves(cart, arm)
    report["training_curve_png"] = str(Path(curve_path).relative_to(ROOT))
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(f"보고서: {REPORT_PATH.relative_to(ROOT)}")
    print("완료")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
