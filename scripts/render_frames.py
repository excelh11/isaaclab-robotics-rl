#!/usr/bin/env python3
"""MuJoCo 장면에서 카메라 프레임을 렌더해 센서 값을 눈으로도 확인합니다.

    python scripts/render_frames.py

``docs/sensor_preview.png``에 3인칭·근접 두 시점을 나란히 저장하고, 픽셀 통계와
깊이(광선 거리) 분포를 돌려줍니다. Isaac Lab의 ``Camera``/``TiledCamera``가 주는
RGB·깊이 배열과 같은 형태의 값을 CPU에서 재현한 것입니다.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "arm3_pick_place.xml"


def render_arm_scene(output: Path, width: int = 480, height: int = 360) -> dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    data.qpos[:3] = [0.9, 0.9, 2.0]
    data.qpos[3:6] = [0.34, 0.0, 0.032]
    data.qpos[6:10] = [1.0, 0.0, 0.0, 0.0]
    data.ctrl[:] = data.qpos[:3]
    for _ in range(200):
        mujoco.mj_step(model, data)

    frames = []
    for camera in ("front", "closeup"):
        camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        renderer = mujoco.Renderer(model, height=height, width=width)
        renderer.update_scene(data, camera=camera_id)
        frames.append(renderer.render().copy())
        renderer.close()

    image = np.concatenate(frames, axis=1)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_png(image, output)
    gray = image.mean(axis=-1)
    return {
        "path": str(output.relative_to(ROOT)),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "depth_probe": depth_probe(data),
    }


def depth_probe(data, camera_index: int = 0) -> dict:
    """큐브를 향해 광선을 쏘고, 광선 거리와 기하학적 거리를 비교합니다."""
    import mujoco

    origin = data.cam_xpos[camera_index].copy()
    cube = data.xpos[int(mujoco.mj_name2id(data.model, mujoco.mjtObj.mjOBJ_BODY, "cube"))].copy()
    direction = cube - origin
    geometric = float(np.linalg.norm(direction))
    direction = direction / geometric
    geom_id = np.zeros(1, dtype=np.int32)
    ray = float(mujoco.mj_ray(data.model, data, origin, direction, None, True, -1, geom_id))
    return {
        "ray_m": round(ray, 4),
        "geometric_m": round(geometric, 4),
        "hit": mujoco.mj_id2name(data.model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id[0])) if geom_id[0] >= 0 else None,
    }


def save_png(image: np.ndarray, path: Path) -> None:
    from PIL import Image

    Image.fromarray(image).save(path)


def main() -> int:
    print(render_arm_scene(ROOT / "docs" / "sensor_preview.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
