#!/usr/bin/env python3
"""저장소 흐름도 두 장을 matplotlib로 그립니다.

    python scripts/make_flow_diagrams.py

``docs/architecture_flow.png``는 열 단계 학습 흐름을 두 열로 나눠 그리고,
``docs/rl_loop_flow.png``는 환경과 정책이 데이터를 주고받는 순환을 그립니다.
흰 배경에 네이비 선과 주황 포인트만 쓰는 선화입니다.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FONT_PATH = "/usr/share/fonts/pickle-hwp/NotoSansCJKkr-Regular.otf"

NAVY = "#1f3a5f"
NAVY_LIGHT = "#e8eef6"
ORANGE = "#b4632a"
ORANGE_LIGHT = "#fdf3ea"
GRAY = "#555f6b"


def setup_font() -> None:
    fm.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["axes.unicode_minus"] = False


def stage_box(ax, x, y, w, h, number, title, detail, accent=False):
    face = ORANGE_LIGHT if accent else NAVY_LIGHT
    edge = ORANGE if accent else NAVY
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.010,rounding_size=0.035",
            linewidth=1.3, edgecolor=edge, facecolor=face,
        )
    )
    circle = Circle((x + 0.24, y + h / 2), 0.155, facecolor="white", edgecolor=edge, linewidth=1.2, zorder=3)
    ax.add_patch(circle)
    ax.text(x + 0.24, y + h / 2 - 0.005, f"{number:02d}", ha="center", va="center", fontsize=9.5, color=edge, zorder=4)
    ax.text(x + 0.50, y + h / 2 + 0.17, title, ha="left", va="center", fontsize=11.5, color=edge)
    ax.text(x + 0.50, y + h / 2 - 0.20, detail, ha="left", va="center", fontsize=8.6, color=GRAY)


def arrow(ax, start, end, color=NAVY, linewidth=1.3, radius=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=12, linewidth=linewidth,
            color=color, shrinkA=1, shrinkB=1, connectionstyle=f"arc3,rad={radius}",
        )
    )


def flow_box(ax, x, y, w, h, title, lines, accent=False, fontsize=11.5):
    face = ORANGE_LIGHT if accent else NAVY_LIGHT
    edge = ORANGE if accent else NAVY
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.04",
            linewidth=1.4, edgecolor=edge, facecolor=face,
        )
    )
    ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="center", fontsize=fontsize, color=edge)
    for index, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.58 - index * 0.30, line, ha="center", va="center", fontsize=9, color=GRAY)


def draw_architecture() -> Path:
    stages = [
        ("설치·환경", "Isaac Sim 5.1 · Isaac Lab 2.3.2 · venv · CUDA · headless"),
        ("장면·관절 제어", "SimulationCfg · InteractiveSceneCfg · ArticulationCfg"),
        ("병렬 환경·센서", "num_envs · Camera · TiledCamera · RayCaster"),
        ("기구학·파지", "DifferentialIKController · Pick → Place"),
        ("주행·LiDAR", "바퀴 이동 로봇 · 광선 거리로 장애물 회피"),
        ("MDP 설계", "ManagerBasedRLEnv · 관측·보상·행동·종료·이벤트"),
        ("PPO 학습", "rsl_rl · RslRlOnPolicyRunnerCfg · 체크포인트 · 재생"),
        ("지형·랜덤화", "TerrainImporter · 난이도 커리큘럼 · 랜덤화"),
        ("G1 서기·보행", "Unitree G1 · 위상·접촉 보상 · 속도 명령 추종"),
        ("확장", "URDF → USD · ROS 2 브리지 · Sim-to-Real"),
    ]
    figure, ax = plt.subplots(figsize=(12.6, 7.4))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 7.4)
    ax.axis("off")

    width, height = 5.35, 0.86
    left_x, right_x = 0.55, 6.75
    top_y = 6.05
    gap = 1.06
    for index in range(5):
        y = top_y - index * gap
        stage_box(ax, left_x, y, width, height, index + 1, *stages[index], accent=index == 0)
    for index in range(5):
        y = top_y - index * gap
        stage_box(ax, right_x, y, width, height, index + 6, *stages[index + 5])

    for index in range(4):
        y = top_y - index * gap
        arrow(ax, (left_x + width / 2, y), (left_x + width / 2, y - (gap - height)))
        arrow(ax, (right_x + width / 2, y), (right_x + width / 2, y - (gap - height)))
    bottom_y = top_y - 4 * gap
    arrow(
        ax,
        (left_x + width, bottom_y + height / 2),
        (right_x, top_y + height / 2),
        radius=-0.12,
    )

    ax.plot([left_x, right_x + width], [1.58, 1.58], color="#c9d2dd", linewidth=1.0)
    ax.text(left_x, 1.30, "GPU 워크스테이션 실행", fontsize=10.5, color=ORANGE)
    ax.text(left_x, 1.03, "envs/ · configs/agents/ · scripts/train_isaaclab.py · scripts/play_isaaclab.py",
            fontsize=8.8, color=GRAY)
    ax.text(left_x, 0.66, "CPU 검증 실행", fontsize=10.5, color=NAVY)
    ax.text(left_x, 0.39, "rl_lab/ · models/ · scripts/verify_rl_basics.py · tests/", fontsize=8.8, color=GRAY)
    ax.text(right_x, 0.86, "두 실행은 같은 이름의 보상 항목과\n하이퍼파라미터를 씁니다.", fontsize=9, color=GRAY, va="center")

    ax.set_title("Isaac Lab 로보틱스 강화학습 흐름", fontsize=16, color=NAVY, pad=10)
    DOCS.mkdir(exist_ok=True)
    path = DOCS / "architecture_flow.png"
    figure.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def draw_rl_loop() -> Path:
    figure, ax = plt.subplots(figsize=(11.6, 6.6))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    flow_box(ax, 0.45, 1.70, 2.75, 1.60, "환경 (num_envs)", ["ManagerBasedRLEnv", "장면 · 물리 · 센서"], accent=True)
    flow_box(ax, 4.35, 4.30, 2.85, 1.45, "롤아웃 수집", ["관측 → 행동 → 보상", "num_steps_per_env"])
    flow_box(ax, 8.20, 4.30, 2.90, 1.45, "이점 추정 (GAE)", ["γ · λ · 종료 마스크", "이점 정규화"])
    flow_box(ax, 8.20, 0.95, 2.90, 1.55, "PPO 갱신", ["clip_param · KL 목표", "가치 손실 · 엔트로피"])
    flow_box(ax, 4.35, 0.95, 2.85, 1.45, "정책 · 가치 함수", ["행동 평균 · 표준편차", "상태 가치"])

    arrow(ax, (3.20, 2.95), (4.35, 4.55), radius=-0.12)
    arrow(ax, (7.20, 5.02), (8.20, 5.02))
    arrow(ax, (9.65, 4.30), (9.65, 2.50))
    arrow(ax, (8.20, 1.72), (7.20, 1.72))
    arrow(ax, (4.35, 1.62), (3.20, 2.20), radius=0.12)

    ax.text(3.62, 4.06, "관측", fontsize=9, color=NAVY)
    ax.text(7.44, 5.16, "보상·종료", fontsize=9, color=NAVY)
    ax.text(9.78, 3.40, "이점·수익", fontsize=9, color=NAVY)
    ax.text(7.40, 1.87, "기울기", fontsize=9, color=NAVY)
    ax.text(3.28, 1.42, "행동 명령", fontsize=9, color=NAVY)

    ax.text(0.45, 6.20, "환경을 이루는 매니저", fontsize=10.5, color=ORANGE)
    managers = [
        ("관측 매니저", "관측 항목 · 잡음"),
        ("보상 매니저", "가중치 × dt"),
        ("행동 매니저", "관절 위치 · IK"),
        ("종료 매니저", "넘어짐 · 에피소드 상한"),
        ("이벤트 매니저", "리셋 · 밀치기 · 질량"),
        ("명령 매니저", "속도 명령 재샘플"),
    ]
    for index, (title, detail) in enumerate(managers):
        y = 5.80 - index * 0.42
        ax.text(0.45, y, title, fontsize=9, color=NAVY)
        ax.text(2.10, y, detail, fontsize=8.6, color=GRAY)

    ax.set_title("정책 학습 순환", fontsize=16, color=NAVY, pad=8)
    DOCS.mkdir(exist_ok=True)
    path = DOCS / "rl_loop_flow.png"
    figure.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def main() -> int:
    setup_font()
    print(draw_architecture().relative_to(ROOT))
    print(draw_rl_loop().relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
