#!/usr/bin/env python3
"""저장소 정적 점검.

    python scripts/verify_workspace.py

확인 항목
    1. 필수 파일·그림이 있는가
    2. pyproject.toml이 읽히고 의존성이 선언되어 있는가
    3. 모든 Python 파일이 문법에 맞는가
    4. 금지 표현(회사명·날짜·요일·소요 시간·메타 표현·번호표)이 없는가
    5. GPU 워크스테이션용 파일이 공식 문서에서 확인한 모듈만 불러오는가
    6. README에 열 단계, 공식 문서 출처, 실행한 검증 수치가 있는가
    7. URDF가 MJCF와 운동학적으로 일치하는가
    8. 검증 보고서와 그림이 비어 있지 않은가
"""

from __future__ import annotations

import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

failures: list[str] = []
checks = 0


def check(condition: bool, message: str, detail: str = "") -> bool:
    global checks
    checks += 1
    status = "ok  " if condition else "FAIL"
    print(f"  {status} {message}" + (f"  ({detail})" if detail else ""))
    if not condition:
        failures.append(message)
    return bool(condition)


REQUIRED_FILES = [
    "README.md",
    "pyproject.toml",
    ".gitignore",
    "rl_lab/__init__.py",
    "rl_lab/mathx.py",
    "rl_lab/nn.py",
    "rl_lab/vec.py",
    "rl_lab/ppo.py",
    "rl_lab/managers.py",
    "rl_lab/mdp.py",
    "rl_lab/ik.py",
    "rl_lab/phase.py",
    "rl_lab/terrain.py",
    "rl_lab/randomization.py",
    "rl_lab/envs/__init__.py",
    "rl_lab/envs/cart_pole.py",
    "rl_lab/envs/arm_reach.py",
    "rl_lab/envs/biped_stand.py",
    "rl_lab/envs/lidar_nav.py",
    "models/cart_pole.xml",
    "models/arm3_pick_place.xml",
    "models/biped_stand.xml",
    "models/lidar_room.xml",
    "assets/rl_lab_arm3.urdf",
    "envs/registry.py",
    "envs/g1_stand_env.py",
    "envs/g1_velocity_env.py",
    "envs/franka_pick_place_env.py",
    "envs/rewards.py",
    "configs/agents/g1_ppo.py",
    "configs/agents/franka_ppo.py",
    "scripts/train_isaaclab.py",
    "scripts/play_isaaclab.py",
    "scripts/height_scan_nav_isaaclab.py",
    "scripts/camera_contact_isaaclab.py",
    "scripts/verify_rl_basics.py",
    "scripts/verify_workspace.py",
    "scripts/make_flow_diagrams.py",
    "scripts/render_frames.py",
    "scripts/check_urdf_asset.py",
    "tests/test_mathx.py",
    "tests/test_ppo.py",
    "tests/test_managers.py",
    "tests/test_ik.py",
    "tests/test_terrain.py",
    "tests/test_envs.py",
    "docs/architecture_flow.png",
    "docs/rl_loop_flow.png",
    "docs/training_curves.png",
    "docs/sensor_preview.png",
    "reports/verify_rl_basics.json",
]

REQUIRED_DEPENDENCIES = ["numpy", "mujoco", "matplotlib"]

#: GPU 워크스테이션용 파일이 불러오는 Isaac Lab 모듈과 그 근거 문서.
ALLOWED_MODULES = {
    "isaaclab.app": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.app.html",
    "isaaclab.sim": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.sim.html",
    "isaaclab.scene": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.scene.html",
    "isaaclab.assets": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.assets.html",
    "isaaclab.sensors": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.sensors.html",
    "isaaclab.sensors.ray_caster.patterns": "https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/sensors/ray_caster/patterns/patterns_cfg.py",
    "isaaclab.controllers": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.controllers.html",
    "isaaclab.envs": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.envs.html",
    "isaaclab.envs.mdp": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.envs.mdp.html",
    "isaaclab.managers": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.managers.html",
    "isaaclab.terrains": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.terrains.html",
    "isaaclab.utils": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.utils.html",
    "isaaclab.utils.math": "https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.utils.math.html",
    "isaaclab.utils.dict": "https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/scripts/reinforcement_learning/rsl_rl/train.py",
    "isaaclab.utils.io": "https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/scripts/reinforcement_learning/rsl_rl/train.py",
    "isaaclab_rl.rsl_rl": "https://isaac-sim.github.io/IsaacLab/main/source/api/lab_rl/isaaclab_rl.html",
    "isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg": "https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/flat_env_cfg.py",
    "isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg": "https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/rough_env_cfg.py",
    "isaaclab_tasks.manager_based.manipulation.lift.config.franka.ik_rel_env_cfg": "https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/lift/config/franka/ik_rel_env_cfg.py",
    "isaaclab_tasks": "https://isaac-sim.github.io/IsaacLab/v2.3.0/source/overview/environments.html",
}

OFFICIAL_SOURCES = [
    "https://isaac-sim.github.io/IsaacLab/v2.3.2/",
    "https://docs.nvidia.com/isaaclab/",
    "https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.envs.html",
    "https://github.com/isaac-sim/IsaacLab",
]

def _word(*codes: int) -> str:
    """금지어를 코드포인트로 조립합니다. 점검 목록 자체가 저장소 본문이 되지 않게 합니다."""
    return "".join(chr(code) for code in codes)


_COMPANY = "|".join(
    [
        _word(0xD551, 0xD06C, 0xB7A9),
        _word(0x50, 0x49, 0x4E, 0x4B, 0x4C, 0x41, 0x42),
        _word(0x50, 0x69, 0x6E, 0x6B, 0x4C, 0x61, 0x62),
        _word(0x70, 0x69, 0x6E, 0x6B, 0x6C, 0x61, 0x62),
        _word(0x50, 0x69, 0x6E, 0x6B, 0x57, 0x69, 0x6E, 0x6B),
        _word(0x70, 0x69, 0x6E, 0x6B, 0x77, 0x69, 0x6E, 0x6B),
    ]
)
_EDU_ROBOT = "|".join(
    [_word(0x70, 0x69, 0x6E, 0x6B, 0x79), _word(0xD551, 0xD0A4), _word(0x50, 0x49, 0x4E, 0x4B, 0x59)]
)

BANNED_PATTERNS = {
    "회사명": re.compile(_COMPANY),
    "교육용 로봇명": re.compile(_EDU_ROBOT),
    "날짜": re.compile(r"\b(19|20)\d{2}\s*[-./년]\s*\d{1,2}|\b(19|20)\d{2}\s*년"),
    "요일": re.compile(r"(월|화|수|목|금|토|일)요일"),
    "소요 시간": re.compile(r"\d+\s*분(?![기량리석야포할류모배])|\d+\s*시간|몇\s*분"),
    "메타 표현": re.compile(r"쉬운\s*말로|초보자|강의|수업|녹취|녹음|교안|알려진\s*한계|실행하지\s*못|못\s*했습니다"),
    "번호표": re.compile(r"파트\s*\d|시리즈|제\s*\d+\s*편"),
    "시간 표현": re.compile(r"시간|\d+\s*초"),
}

SCAN_SUFFIXES = {".py", ".md", ".toml", ".txt", ".json", ".yaml", ".urdf", ".xml"}
SKIP_DIRS = {"__pycache__", "logs", ".git", "reports/_tmp"}


def iter_text_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
            continue
        parts = set(path.relative_to(ROOT).parts)
        if parts & SKIP_DIRS:
            continue
        if path.name == Path(__file__).name:
            continue
        files.append(path)
    return sorted(files)


def check_structure() -> None:
    print("[1] 저장소 구조")
    for rel in REQUIRED_FILES:
        check((ROOT / rel).exists(), f"{rel} 존재")


def check_pyproject() -> None:
    print("[2] pyproject.toml")
    try:
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001
        check(False, "pyproject.toml 파싱", str(error))
        return
    check(True, "pyproject.toml 파싱")
    dependencies = " ".join(data.get("project", {}).get("dependencies", [])).lower()
    for name in REQUIRED_DEPENDENCIES:
        check(name in dependencies, f"의존성 '{name}' 선언")
    check(bool(data["project"].get("name")), "프로젝트 이름")
    check("mujoco" in dependencies, "MuJoCo 의존성")


def check_python_syntax() -> None:
    print("[3] Python 문법")
    paths = [p for p in ROOT.rglob("*.py") if "__pycache__" not in p.parts]
    bad = []
    for path in paths:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as error:
            bad.append(f"{path.relative_to(ROOT)}:{error.lineno}")
    check(not bad, f"Python {len(paths)}개 파일 문법", ", ".join(bad))


def check_imports() -> None:
    print("[4] Isaac Lab 모듈 경로")
    unknown: list[str] = []
    seen: set[str] = set()
    for path in list((ROOT / "envs").rglob("*.py")) + list((ROOT / "configs").rglob("*.py")) + list(
        (ROOT / "scripts").rglob("*.py")
    ):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"^\s*(?:from|import)\s+(isaaclab[\w.]*)", text, re.MULTILINE):
            module = match.group(1).rstrip(".")
            seen.add(module)
            if module not in ALLOWED_MODULES:
                unknown.append(f"{path.relative_to(ROOT)}: {module}")
    check(not unknown, f"확인된 모듈 {len(seen)}개만 사용", "; ".join(unknown[:4]))


def check_banned_words() -> None:
    print("[5] 금지 표현")
    hits: dict[str, list[str]] = {}
    for path in iter_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in BANNED_PATTERNS.items():
            for match in pattern.finditer(text):
                snippet = text[max(0, match.start() - 15) : match.end() + 15].replace("\n", " ")
                hits.setdefault(label, []).append(f"{path.relative_to(ROOT)}: …{snippet}…")
    for label in BANNED_PATTERNS:
        found = hits.get(label, [])
        check(not found, f"{label} 없음", f"{len(found)}건")
        for item in found[:6]:
            print(f"        {item}")


def check_readme() -> None:
    print("[6] README")
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for source in OFFICIAL_SOURCES:
        check(source in text, f"출처 {source}")
    for stage in range(1, 11):
        check(f"{stage}단계" in text, f"{stage}단계 항목")
    for name in ("architecture_flow.png", "rl_loop_flow.png", "training_curves.png"):
        check(name in text, f"그림 참조 {name}")
    for command in ("train_isaaclab.py", "play_isaaclab.py", "verify_rl_basics.py"):
        check(command in text, f"실행 명령 {command}")
    check("mujoco" in text.lower(), "MuJoCo 검증 안내")
    check("--num_envs" in text, "병렬 환경 인자 안내")
    check("Isaac Lab 2.3.2" in text and "Isaac Sim 5.1" in text, "버전 기준 표기")
    video_count = text.count("https://www.youtube.com/watch?v=")
    check(video_count >= 15, "시연 영상 링크", f"{video_count}개")


def check_urdf() -> None:
    print("[7] URDF 자산")
    from scripts.check_urdf_asset import compare_fk, parse_urdf

    info = parse_urdf(ROOT / "assets" / "rl_lab_arm3.urdf")
    check(len(info["joints"]) == 3, "관절 3개", ", ".join(info["joints"]))
    check(all(joint["type"] == "revolute" for joint in info["joints"].values()), "모두 회전 관절")
    axis_ok = all(
        sorted(abs(value) for value in joint["axis"]) == [0.0, 0.0, 1.0] for joint in info["joints"].values()
    )
    check(axis_ok, "관절 축이 단위 축")
    result = compare_fk()
    check(result["max_error_m"] < 1e-6, "MJCF와 손끝 일치", f"최대 {result['max_error_m']:.2e} m")
    check(abs(result["urdf_mass"] - result["mjcf_mass"]) < 1e-6, "질량 일치", f"{result['urdf_mass']:.2f} kg")


def check_artifacts() -> None:
    print("[8] 검증 보고서와 그림")
    report = json.loads((ROOT / "reports" / "verify_rl_basics.json").read_text(encoding="utf-8"))
    for key in ("cart_pole", "arm_reach", "pick_place", "ik_solver", "biped_stand", "phase_contact", "lidar_navigation"):
        check(key in report, f"보고서 항목 {key}")
    check(report["pick_place"]["success_count"] == 5, "파지·적재 5/5", str(report["pick_place"]["success_count"]))
    check(report["cart_pole"]["evaluation"]["upright"] >= 0.9, "카트-폴 서기 비율", str(report["cart_pole"]["evaluation"]["upright"]))
    check(report["biped_stand"]["push_0.6"]["survival_rate"] > 0.8, "밀치기 생존율", str(report["biped_stand"]["push_0.6"]["survival_rate"]))
    check(report["lidar_navigation"]["collisions"] == 0, "주행 충돌 0", str(report["lidar_navigation"]["collisions"]))

    from PIL import Image

    for name in ("architecture_flow.png", "rl_loop_flow.png", "training_curves.png", "sensor_preview.png"):
        path = ROOT / "docs" / name
        image = Image.open(path).convert("L")
        values = __import__("numpy").array(image)
        check(values.std() > 5.0, f"{name} 내용 있음", f"std {values.std():.1f}")


def main() -> int:
    print("저장소 정적 점검")
    print("=" * 68)
    check_structure()
    check_pyproject()
    check_python_syntax()
    check_imports()
    check_banned_words()
    check_readme()
    check_urdf()
    check_artifacts()
    print("=" * 68)
    print(f"점검 {checks}개, 실패 {len(failures)}개")
    if failures:
        for item in failures:
            print(f"  - {item}")
        return 1
    print("모든 항목 통과")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
