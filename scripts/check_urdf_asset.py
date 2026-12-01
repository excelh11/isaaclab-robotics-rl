#!/usr/bin/env python3
"""URDF 자산을 점검하고 MJCF 장면과 운동학을 대조합니다.

    python scripts/check_urdf_asset.py

하는 일
    1. URDF를 XML로 읽어 링크·관절·질량·관절 한계를 확인합니다.
    2. MuJoCo로 URDF를 불러와 무작위 관절각 100개에서 손끝 위치를 계산합니다.
    3. 같은 관절각에서 MJCF(``models/arm3_pick_place.xml``)의 ``tcp`` 사이트와 비교합니다.
    4. GPU 워크스테이션에서 쓸 USD 변환 명령을 출력합니다.

Isaac Lab은 URDF를 실행 중에 읽지 않고 한 번 USD로 변환해 씁니다. 변환은
``scripts/tools/convert_urdf.py``(``UrdfConverter``)가 맡고, 이 스크립트는 그 전에
원본 URDF가 의도한 기구와 맞는지 CPU에서 확인하는 단계입니다.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets" / "rl_lab_arm3.urdf"
MJCF = ROOT / "models" / "arm3_pick_place.xml"
TIP_OFFSET = 0.20


def parse_urdf(path: Path) -> dict:
    tree = ET.parse(path)
    robot = tree.getroot()
    links = {}
    for link in robot.findall("link"):
        inertial = link.find("inertial")
        mass = float(inertial.find("mass").attrib["value"]) if inertial is not None else 0.0
        links[link.attrib["name"]] = mass
    joints = {}
    for joint in robot.findall("joint"):
        limit = joint.find("limit")
        joints[joint.attrib["name"]] = {
            "type": joint.attrib["type"],
            "parent": joint.find("parent").attrib["link"],
            "child": joint.find("child").attrib["link"],
            "axis": [float(v) for v in joint.find("axis").attrib["xyz"].split()],
            "lower": float(limit.attrib["lower"]) if limit is not None else None,
            "upper": float(limit.attrib["upper"]) if limit is not None else None,
        }
    return {"name": robot.attrib["name"], "links": links, "joints": joints}


def compare_fk(seed: int = 0, samples: int = 100) -> dict:
    import mujoco

    urdf_model = mujoco.MjModel.from_xml_path(str(URDF))
    urdf_data = mujoco.MjData(urdf_model)
    mjcf_model = mujoco.MjModel.from_xml_path(str(MJCF))
    mjcf_data = mujoco.MjData(mjcf_model)
    tip_body = int(mujoco.mj_name2id(urdf_model, mujoco.mjtObj.mjOBJ_BODY, "link3"))
    tcp_site = int(mujoco.mj_name2id(mjcf_model, mujoco.mjtObj.mjOBJ_SITE, "tcp"))
    rng = np.random.default_rng(seed)
    errors = []
    for _ in range(samples):
        q = rng.uniform([-2.6, -2.4, -2.4], [2.6, 2.4, 2.4])
        urdf_data.qpos[:] = q
        mujoco.mj_forward(urdf_model, urdf_data)
        rotation = urdf_data.xmat[tip_body].reshape(3, 3)
        tip = urdf_data.xpos[tip_body] + rotation @ np.array([0.0, 0.0, TIP_OFFSET])
        mjcf_data.qpos[:3] = q
        mujoco.mj_forward(mjcf_model, mjcf_data)
        errors.append(float(np.linalg.norm(tip - mjcf_data.site_xpos[tcp_site])))
    arm_bodies = ["base", "link1", "link2", "link3"]
    mjcf_mass = sum(
        float(mjcf_model.body_mass[mujoco.mj_name2id(mjcf_model, mujoco.mjtObj.mjOBJ_BODY, name)]) for name in arm_bodies
    )
    urdf_mass = sum(
        float(urdf_model.body_mass[mujoco.mj_name2id(urdf_model, mujoco.mjtObj.mjOBJ_BODY, name)])
        for name in ("link1", "link2", "link3")
    ) + 3.0  # URDF의 base_link는 월드에 고정되므로 모델에서 빠집니다.
    return {
        "samples": samples,
        "max_error_m": float(np.max(errors)),
        "mean_error_m": float(np.mean(errors)),
        "urdf_joints": int(urdf_model.njnt),
        "urdf_mass": urdf_mass,
        "mjcf_mass": mjcf_mass,
    }


def main() -> int:
    info = parse_urdf(URDF)
    print(f"URDF: {info['name']}")
    for name, mass in info["links"].items():
        print(f"  링크 {name:10s} 질량 {mass:.2f} kg")
    for name, joint in info["joints"].items():
        print(
            f"  관절 {name:8s} {joint['type']:9s} {joint['parent']} → {joint['child']} "
            f"축 {joint['axis']} 범위 {joint['lower']} ~ {joint['upper']}"
        )
    result = compare_fk()
    print(
        f"손끝 대조 {result['samples']}회 | 최대 오차 {result['max_error_m']:.2e} m | "
        f"평균 {result['mean_error_m']:.2e} m"
    )
    print(f"질량 URDF {result['urdf_mass']:.2f} kg | MJCF {result['mjcf_mass']:.2f} kg")
    print()
    print("GPU 워크스테이션에서 USD로 변환:")
    print(
        "  ./isaaclab.sh -p scripts/tools/convert_urdf.py assets/rl_lab_arm3.urdf "
        "assets/rl_lab_arm3.usd --merge-joints --joint-stiffness 400 --joint-damping 40 --joint-target-type position"
    )
    return 0 if result["max_error_m"] < 1e-6 else 1


if __name__ == "__main__":
    raise SystemExit(main())
