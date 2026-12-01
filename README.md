# Isaac Lab 로보틱스 강화학습

Isaac Sim과 Isaac Lab 위에서 로봇 강화학습 환경을 만들고, PPO로 정책을 학습하고, 학습한 정책을 다시 장면에 올려 확인하는 흐름을 열 단계로 나눠 담았습니다. 설치와 장면 구성에서 출발해 병렬 환경과 센서, 역기구학 파지, 지형과 도메인 랜덤화를 거쳐 휴머노이드 보행과 URDF·ROS 2 확장까지 이어지며, 단계마다 공식 문서에서 확인한 클래스 이름과 실행 인자를 그대로 씁니다.


## 왜 강화학습이 필요한가

로봇에게 팔을 뻗어 물체를 집거나 두 다리로 균형을 잡고 걷게 하려면, 관절 각도와 힘을 상황마다 일일이 수식으로 짜 넣기 어렵습니다. 바닥 마찰이 조금 달라지거나 예상치 못한 방향에서 밀치는 힘이 들어오면 고정된 제어 규칙은 쉽게 무너지고, 사람이 직접 조종해 시연 데이터를 모으는 방식도 넘어지고 다시 일어나는 수많은 경계 상황까지 모두 담기에는 한계가 있습니다.

강화학습은 원하는 결과에 가까운 움직임에는 보상을 주고 넘어지거나 궤도를 벗어나면 감점을 주는 방식으로, 로봇이 시뮬레이션 안에서 수천 번씩 스스로 시도하며 제어 정책을 찾아가게 만듭니다. 특히 GPU 위에서 수천 개의 가상 환경을 동시에 돌릴 수 있는 Isaac Lab을 쓰면, 현실에서는 위험하거나 비용이 큰 시행착오를 빠르게 압축해 검증한 뒤 실제 로봇으로 옮길 수 있습니다.

## 기획 의도

로보틱스 강화학습을 처음 접하면 보통 이미 완성된 학습 명령만 한 줄 실행해 보고 끝나기 쉬워서, 관측과 보상이 어떤 원리로 맞물려 동작하는지 감을 잡기 어렵습니다. 이 저장소는 시뮬레이션 장면 구성과 관절 제어, 센서와 역기구학 같은 기본기에서 출발해 `ManagerBasedRLEnv` 구조 설계, PPO 정책 학습, 지형 난이도와 도메인 랜덤화, 휴머노이드 Unitree G1 보행, URDF·ROS 2 확장까지 하나의 흐름으로 연결하도록 구성했습니다.

모든 코드는 NVIDIA Isaac Lab 공식 문서의 모듈 경로와 설정 규격에 맞춰 작성해 GPU 워크스테이션에서 바로 학습과 재생에 쓸 수 있으며, 동시에 보상 수식·역기구학·지형·센서 계산이 실제로 의도대로 동작하는지 CPU 환경에서도 수치로 검증할 수 있게 확인하였습니다. 
GPU 워크스테이션에서 도는 코드와 이 저장소에서 실제로 돌려 수치를 남긴 CPU 검증 코드를 함께 두었습니다. Isaac Lab은 GPU와 시뮬레이터 바이너리를 요구하므로, 환경 구성이 의도대로 계산되는지는 MuJoCo와 numpy로 같은 수식을 옮겨 확인했습니다. 두 갈래는 같은 이름의 보상 항목(`track_lin_vel_xy_exp`, `base_height_exp`, `feet_air_time_positive_biped`, `action_rate_l2` 등)과 같은 하이퍼파라미터(`clip_param`, `desired_kl`, `gamma`, `lam`)를 쓰므로, CPU에서 확인한 계산이 Isaac Lab 설정에 그대로 대응합니다.
```

![열 단계 흐름](docs/architecture_flow.png)

## 1. 실제로 돌려 확인한 결과

`python scripts/verify_rl_basics.py`를 이 저장소에서 그대로 실행해 남긴 값입니다. 표의 오른쪽은 그 값이 나온 근거 파일입니다.

| 확인 항목 | 결과 | 근거 |
| --- | --- | --- |
| 카트-폴 PPO 학습 | 평균 에피소드 길이 18.2 → 500 스텝(상한) | `reports/verify_rl_basics.json` |
| 카트-폴 학습 후 평가 | 10회 모두 서 있음<br>막대 각도 0.086도<br>속도 명령 오차 0.177 m/s | `cart_pole.evaluation` |
| 카트-폴 정책 크기 | 파라미터 9,347개 | `cart_pole.policy_parameters` |
| 3축 팔 추종 학습 | 손끝-목표 거리 79.1 mm → 28.0 mm<br>2 cm 이내 성공 50% | `arm_reach` |
| 3축 팔 정책 크기 | 파라미터 9,991개<br>행동 표준편차 0.145–0.163 | `arm_reach.noise_std` |
| 역기구학 해 잔차 | 5.21e-17 m(기계 정밀도) | `ik_solver.solver_residual_m` |
| 실제 팔 추종 오차 | 평균 4.10 mm<br>최대 5.46 mm | `ik_solver.arm_tracking_error_mm` |
| 파지(Pick) → 적재(Place) | 5/5 성공<br>트레이 오차 11.35 mm<br>최대 추종 오차 22.91 mm | `pick_place` |
| 휴머노이드 서기, 밀치기 ±0.6 m/s | 28/32 생존(1000 스텝)<br>평균 기울기 0.75도 | `biped_stand.push_0.6` |
| 휴머노이드 서기, 밀치기 ±0.8 m/s | 8/32 생존 | `biped_stand.push_0.8` |
| 보행 위상과 접지력 | 상관계수 −0.496<br>위상 신호 크기 오차 2.22e-16 | `phase_contact` |
| LiDAR 회피 주행 | 20회 중 17회 목표 도달<br>충돌 0회<br>성공 시 평균 343 스텝 | `lidar_navigation` |
| 지형 생성 | 격자 640×320<br>난이도 0 → 1<br>최대 경사 25.0도 | `terrain` |
| 도메인 랜덤화 | 질량 배율 0.8–1.25(평균 1.024)<br>마찰 0.6–1.2 | `randomization` |
| 카메라·광선 센서 | 960×360 프레임<br>광선 1.7231 m 대 기하 거리 1.7571 m | `sensors` |
| 단위 시험 | 50개 전부 통과 | `python -m unittest discover -s tests` |
| 정적 점검 | 실패 0건 | `python scripts/verify_workspace.py` |

![학습 곡선](docs/training_curves.png)

왼쪽은 카트-폴 정책의 평균 에피소드 길이, 오른쪽은 3축 팔 정책의 스텝당 평균 보상입니다. 카트-폴은 40번째 갱신 무렵 에피소드 상한에 도달하고, 3축 팔은 보상이 완만하게 오르면서 손끝 오차가 줄어듭니다.

![센서 화면](docs/sensor_preview.png)

MuJoCo 장면을 두 시점에서 렌더한 화면입니다. 왼쪽은 책상 전체를 보는 3인칭, 오른쪽은 큐브와 트레이를 가까이 보는 시점이며, 같은 장면에서 쏜 광선이 큐브에 맞아 1.7231 m를 돌려주고 기하학적 거리 1.7571 m와 34 mm 차이를 보입니다. 이 차이는 광선이 큐브 표면에서 멈추기 때문입니다.

## 2. 저장소 구조

| 경로 | 내용 |
| --- | --- |
| `envs/g1_stand_env.py` | Unitree G1 서기 과제. 속도 명령을 0으로 고정하고 밀치기 이벤트를 켬 |
| `envs/g1_velocity_env.py` | G1 보행 과제. 속도 명령 폭 확장, 질량·마찰·밀치기 랜덤화, 지형 커리큘럼 |
| `envs/franka_pick_place_env.py` | Franka 파지·적재 과제. 미분 역기구학 행동과 목표 지점 보상 |
| `envs/rewards.py` | 목표 지점 지수 보상과 성공 종료 항목 |
| `envs/registry.py` | 과제 ID와 환경·에이전트 설정 진입점 등록 |
| `configs/agents/g1_ppo.py` | G1용 `RslRlOnPolicyRunnerCfg` |
| `configs/agents/franka_ppo.py` | Franka용 `RslRlOnPolicyRunnerCfg` |
| `scripts/train_isaaclab.py` | 등록된 과제를 rsl_rl PPO로 학습 |
| `scripts/play_isaaclab.py` | 체크포인트 재생, 영상 녹화, JIT·ONNX 내보내기 |
| `scripts/height_scan_nav_isaaclab.py` | RayCaster 높이 스캔으로 장애물 회피 주행 |
| `scripts/camera_contact_isaaclab.py` | TiledCamera와 ContactSensor 값 수집 |
| `rl_lab/` | CPU 검증용 계산 묶음. 회전·PPO·매니저·역기구학·지형·랜덤화 |
| `rl_lab/envs/` | MuJoCo 장면 위의 카트-폴·3축 팔·휴머노이드·이동 로봇 환경 |
| `models/` | MuJoCo XML 네 개 |
| `assets/rl_lab_arm3.urdf` | 3축 팔 URDF. `scripts/tools/convert_urdf.py` 입력 |
| `scripts/verify_rl_basics.py` | 표의 수치를 만드는 검증 실행 |
| `scripts/verify_workspace.py` | 파일·문법·금지어·모듈 경로·그림 정적 점검 |
| `scripts/check_urdf_asset.py` | URDF와 MJCF의 운동학·질량 대조 |
| `scripts/make_flow_diagrams.py`, `scripts/render_frames.py` | 흐름도와 센서 화면 생성 |
| `tests/` | `unittest` 시험 6종, 50개 |
| `docs/` | 흐름도·학습 곡선·센서 화면 |
| `reports/` | 검증 보고서 JSON |

## 3. 1단계 설치와 환경

이 저장소는 Isaac Sim 5.1과 Isaac Lab 2.3.2를 한 쌍으로 맞춘 조합을 기준으로 삼았습니다. 두 프로그램은 릴리스마다 짝이 바뀌므로, 설치 전에 Isaac Lab 저장소의 태그와 Isaac Sim 버전을 함께 확인합니다. 우분투 24.04에서 기본 컴파일러는 13이라 Isaac Lab의 네이티브 확장을 빌드할 때 어긋나므로, 11로 고정해 두고 파이썬은 3.11 가상환경을 따로 만듭니다.

```bash
sudo apt update && sudo apt install -y build-essential cmake git-lfs gcc-11 g++-11 \
    libgl1 libglvnd0 libegl1 libglu1-mesa libxext6 libxrender1 libxi6 libxrandr2 libxinerama1 libxcursor1 libsm6
sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-11 200
sudo update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-11 200

sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt install -y python3.11 python3.11-venv python3.11-dev

mkdir -p ~/isaac && cd ~/isaac
python3.11 -m venv env_isaaclab
source env_isaaclab/bin/activate
pip install --upgrade pip
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install flatdict==4.0.1 --no-build-isolation

git clone https://github.com/isaac-sim/IsaacLab.git --branch v2.3.2
cd IsaacLab && ./isaaclab.sh -i
```

`./isaaclab.sh -i`는 Isaac Lab의 확장들을 editable 모드로 설치하므로, 소스를 고치면 다시 설치하지 않아도 다음 실행부터 반영됩니다. Isaac Sim을 소스에서 빌드해 쓰는 경로라면 Git LFS로 대용량 에셋을 먼저 받아 두어야 하는데, `git lfs pull`을 건너뛰면 포인터 파일만 남아 빌드가 중간에 멈춥니다.

GPU가 여러 장이면 `--device cuda:1`처럼 연산 장치를 지정하고, 화면 없는 서버에서는 `--headless`를 붙입니다. 렌더링이 필요한 카메라·영상 작업에서만 `--enable_cameras`를 함께 켭니다.

```bash
python scripts/train_isaaclab.py --task RLLab-G1-Stand-v0 --num_envs 4096 --headless --device cuda:0
```

이 저장소의 과제는 `import envs`로 등록되고, 학습 스크립트는 `gym.make`로 환경을 만든 뒤 `RslRlVecEnvWrapper`를 씌워 rsl_rl의 `OnPolicyRunner`에 넘깁니다. Isaac Lab 3.0부터는 `uv run isaaclab train --rl_library rsl_rl --task ...`처럼 통합 CLI로 실행할 수 있고, `--task`·`--num_envs`·`--headless` 인자 이름은 같습니다.

## 4. 2단계 장면과 관절 제어

장면은 `SimulationCfg`가 물리 스텝 간격과 연산 장치를 정하고, `InteractiveSceneCfg`가 환경 개수·간격·복제 방식을 정한 뒤, `ArticulationCfg`가 로봇의 USD 파일과 초기 자세, 액추에이터를 묶는 순서로 구성합니다.

```python
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg

scene_cfg = InteractiveSceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=True)
sim_cfg = SimulationCfg(dt=0.005, device="cuda:0")
```

장면 구성을 바꿔 가며 확인한 화면은 [장면 설계 1](https://www.youtube.com/watch?v=3_Re6QP-_-o), [장면 설계 2](https://www.youtube.com/watch?v=mQD-13hE5-k), [장면 설계 3](https://www.youtube.com/watch?v=QhpRqTl-dcU)에 남겨 두었습니다. 지면과 조명, 로봇, 물체를 넣는 순서를 화면으로 대조하면 설정 클래스가 장면의 어느 부분을 만드는지 바로 보입니다.

로봇은 `assets/`의 USD를 `prim_path`에 복제하고, 초기 관절 자세와 액추에이터 게인을 함께 지정합니다. 액추에이터는 `isaaclab.actuators`의 암시적 PD(`ImplicitActuatorCfg`)를 쓰면 `stiffness`·`damping`만으로 위치 제어가 되고, 토크 제어가 필요하면 별도 액추에이터로 바꿉니다.

| 제어 방식 | 명령 | 쓰는 곳 |
| --- | --- | --- |
| 위치 | `set_joint_position_target` | 보행·서기 정책의 기본 행동 |
| 속도 | `set_joint_velocity_target` | 바퀴 굴림, 컨베이어 |
| 토크 | `set_joint_effort_target` | 힘 제어, 접촉 실험 |

관절 목표를 바꿔 가며 팔이 따라오는 모습은 [관절 제어 1](https://www.youtube.com/watch?v=ge8hQ_odNJw), [관절 제어 2](https://www.youtube.com/watch?v=yLIPpL-yG5o), [관절 제어 3](https://www.youtube.com/watch?v=lIsbke-CGxA)에서 확인할 수 있습니다. 위치 목표를 계단처럼 올릴 때와 속도 목표를 줄 때의 응답 차이를 나란히 볼 수 있게 찍었습니다.

환경 스텝과 물리 스텝은 다릅니다. `decimation`이 물리 스텝을 몇 번 밟아 환경 스텝 하나를 만들지 정하므로, `sim.dt=0.005`에 `decimation=4`면 정책은 50 Hz로 행동하고 물리는 200 Hz로 계산됩니다. 이 비율이 맞지 않으면 접촉이 튀거나 정책이 늦게 반응합니다.

## 5. 3단계 병렬 환경과 센서

`num_envs`는 한 번에 굴리는 환경 수이고, Isaac Lab은 이 값만큼 장면을 복제해 GPU에서 동시에 밟습니다. 4,096개를 쓰면 한 번의 반복으로 4,096배의 경험을 모으지만, GPU 메모리와 렌더링 비용이 함께 늘어나므로 카메라를 붙일 때는 1,024–2,048부터 시작합니다.

| 센서 | 클래스 | 핵심 인자 |
| --- | --- | --- |
| 카메라 | `CameraCfg`, `TiledCameraCfg` | `prim_path`, `data_types`, `width`, `height`, `update_period` |
| 광선 | `RayCasterCfg` | `prim_path`, `mesh_prim_paths`, `pattern_cfg`, `ray_alignment`, `max_distance` |
| 접촉 | `ContactSensorCfg` | `prim_path`, `history_length`, `track_air_time`, `force_threshold` |
| 관성 | `ImuCfg` | `prim_path`, `update_period` |

환경 수를 늘렸을 때 장면이 어떻게 복제되는지는 [병렬 환경](https://www.youtube.com/watch?v=ofT-4CL8TDA)에, 카메라 렌더링을 켠 화면은 [카메라 센서](https://www.youtube.com/watch?v=20KXWSODPQk)에 담았습니다. 두 화면을 보면 `num_envs`와 `enable_cameras`가 각각 무엇을 늘리는지 구분됩니다.

`prim_path`에는 `{ENV_REGEX_NS}`를 써서 환경마다 같은 이름의 센서를 붙입니다. `update_period=0.0`이면 매 물리 스텝마다 갱신하고, 값을 크게 두면 센서 계산을 건너뛰어 학습 속도를 올릴 수 있습니다. 접촉 센서의 `track_air_time=True`는 발이 땅에서 떠 있던 스텝을 누적해 주므로, 보행 보상의 발 공중 보상 항목이 이 값을 그대로 씁니다.

CPU 검증에서는 같은 개념을 MuJoCo로 옮겨 확인했습니다. 72개 광선을 9개 구역으로 줄여 관측 13차원을 만들고, 접촉력은 접촉점마다 법선 방향 힘을 합산해 발별로 기록합니다.

| 확인 | 값 |
| --- | --- |
| 렌더 프레임 | 960×360, 평균 밝기 233.4, 표준편차 54.9 |
| 광선 거리 대 기하 거리 | 1.7231 m 대 1.7571 m(표면에서 멈춤) |
| 발 접촉력 평균 | 왼발 110.78 N, 오른발 160.72 N |
| 광선 72개 → 구역 9개 | 관측 13차원 |

```bash
python scripts/render_frames.py
```

## 6. 4단계 기구학과 파지·적재

손끝 자세를 목표로 주고 관절각을 반복해서 푸는 방식이 미분 역기구학입니다. Isaac Lab은 `DifferentialIKController`로 이 계산을 맡기고, 행동 항목 `DifferentialInverseKinematicsActionCfg`가 정규화된 행동을 손끝 자세 변화로 바꿔 컨트롤러에 넘깁니다.

```python
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg

actions_cfg = {
    "arm_action": DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="panda_hand",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
        scale=0.5,
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.107]),
    )
}
```

역행렬 방법은 `pinv`, `svd`, `trans`, `dls` 네 가지이고, 감쇠 최소자승(`dls`)의 감쇠 계수 기본값은 0.01입니다. 특이점 근처에서는 야코비안의 특이값이 0에 가까워져 관절각이 크게 튀는데, 감쇠항이 그 크기를 눌러 줍니다.

파지와 적재는 큐브 들어올리기 과제(`FrankaCubeLiftEnvCfg`)를 물려받아 만듭니다. 목표 지점 보상과 성공 종료를 더하면 정책이 큐브를 집어 정해진 자리로 옮깁니다.

| 항목 | 값 |
| --- | --- |
| 행동 | 손끝 상대 자세 6차원 |
| 보상 | 들어올림 보상 + 목표 지점 지수 보상(가중치 2.0) |
| 성공 종료 | 목표 반경 4 cm 이내, 높이 8 cm 이하 |
| 에피소드 길이 | 8 s(800 스텝) |

순기구학으로 손끝 위치를 계산하는 장면은 [순기구학](https://www.youtube.com/watch?v=N-m524r2y9U), 감쇠 최소자승 역기구학으로 손끝을 목표에 붙이는 장면은 [미분 역기구학](https://www.youtube.com/watch?v=Jy3mYyuuaVw), 큐브를 집어 옮기는 장면은 [파지·적재](https://www.youtube.com/watch?v=ZFMPk1Kf2I8)에 있습니다.

CPU 검증에서는 세 관절 팔로 같은 계산을 확인했습니다. 감쇠 계수 0.02, 목표당 80회 반복으로 해 잔차가 5.21e-17 m까지 떨어졌고, 실제 액추에이터가 목표를 따라간 뒤의 손끝 오차는 평균 4.10 mm였습니다. 파지·적재는 큐브 자리 다섯 곳에서 모두 성공했고, 트레이 중심에서 평균 11.35 mm 떨어진 곳에 놓였습니다.

## 7. 5단계 주행과 LiDAR

바퀴 이동 로봇은 전진 속도와 각속도 두 값으로 움직이므로, 장애물 회피는 광선 거리에서 진행 방향의 여유를 읽어 조향을 정하는 문제로 줄어듭니다. Isaac Lab에서는 `RayCaster`를 로봇 몸체에 붙이고 `ray_alignment="yaw"`로 두면 몸체가 기울어도 광선이 수평을 유지합니다.

```python
from isaaclab.sensors import RayCasterCfg
from isaaclab.sensors.ray_caster.patterns import GridPatternCfg

height_scanner = RayCasterCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base",
    ray_alignment="yaw",
    pattern_cfg=GridPatternCfg(resolution=0.1, size=(2.0, 2.0)),
    mesh_prim_paths=["/World/ground"],
    max_distance=2.0,
)
```

CPU 검증은 방 4개 벽과 상자 4개를 둔 10 m × 8 m 공간에서 했습니다. 72개 광선을 9구역으로 줄여 최소 거리를 읽고, 진행이 막히면 정해진 쪽으로 돌아 빠져나온 뒤 다시 목표를 향합니다.

| 확인 | 값 |
| --- | --- |
| 목표 도달 | 20회 중 17회 |
| 충돌 | 0회(광선 최소 거리 0.13 m 기준) |
| 성공 시 평균 | 343 스텝 |
| 관측 | 목표 거리 1 + 방위 2 + 구역 9 + 예비 1 = 13차원 |

```bash
python scripts/height_scan_nav_isaaclab.py --headless --steps 600
```

## 8. 6단계 강화학습 환경 설계

`ManagerBasedRLEnv`는 환경을 여섯 매니저로 나눠 맡깁니다. 정책을 짜는 일과 보상·종료·랜덤화를 고치는 일이 분리되므로, 같은 장면에서 보상만 바꿔 비교하기가 쉬워집니다.

| 매니저 | 맡는 일 | 설정 예 |
| --- | --- | --- |
| 관측 | 항목·잡음·정규화 | `ObsTerm(func=mdp.base_ang_vel, noise=...)` |
| 보상 | 항목별 가중치, dt 곱 | `RewTerm(func=..., weight=1.0, params={...})` |
| 행동 | 관절 위치·IK·속도 명령 | `JointActionCfg`, `DifferentialInverseKinematicsActionCfg` |
| 종료 | 넘어짐·접촉·에피소드 상한 | `DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.7})` |
| 이벤트 | 리셋·밀치기·질량·마찰 | `EventTerm(func=mdp.push_robot, mode="interval")` |
| 명령 | 속도·목표 재샘플 | `UniformVelocityCommandCfg` |

보상은 항목 값에 가중치와 물리 스텝 간격을 곱해 더합니다. 그래서 `weight=1.0`인 항목이 한 스텝에 주는 보상은 `1.0 × dt`이고, 50 Hz 환경에서는 0.02입니다. 이 규칙을 알고 있어야 보상 합의 크기를 가늠할 수 있습니다.

![학습 순환](docs/rl_loop_flow.png)

CPU 검증에서는 같은 구조를 numpy로 옮겨 매니저별 동작을 시험했습니다. 보상 합이 `가중치 × 항목 × dt`인지, 종료가 `time_out`과 구분되는지, 이벤트가 `startup`·`reset`·`interval` 모드별로 정확한 환경에만 적용되는지, 명령이 재샘플 시각에만 바뀌는지를 50개 시험으로 확인합니다.

## 9. 7단계 PPO 학습과 평가

학습은 rsl_rl의 `OnPolicyRunner`가 맡고, 설정은 `RslRlOnPolicyRunnerCfg`에 담습니다. 항목 이름은 rsl_rl 문서의 표와 같습니다.

| 항목 | 값 | 뜻 |
| --- | --- | --- |
| `num_steps_per_env` | 24 | 갱신 한 번에 환경마다 모으는 스텝 |
| `num_learning_epochs` | 5 | 모은 데이터를 몇 번 재사용하는지 |
| `num_mini_batches` | 4 | 한 에폭을 나누는 미니배치 수 |
| `clip_param` | 0.2 | 확률비를 자르는 폭 |
| `gamma`, `lam` | 0.99, 0.95 | 할인율과 GAE 계수 |
| `desired_kl` | 0.01 | 적응 학습률이 목표로 두는 KL |
| `entropy_coef` | 0.008 | 탐색을 유지하는 엔트로피 가중치 |
| `init_noise_std` | 1.0 | 행동 표준편차의 시작값 |

정책망과 가치망은 `RslRlPpoActorCriticCfg`로 크기와 활성화를 정합니다. 학습이 끝나면 체크포인트가 `logs/rsl_rl/<실험 이름>/<시각>/model_<반복>.pt`로 쌓이고, `play_isaaclab.py`가 그 파일을 읽어 정책을 재생합니다.

```bash
python scripts/train_isaaclab.py --task RLLab-G1-Velocity-v0 --num_envs 4096 --headless
python scripts/play_isaaclab.py --task RLLab-G1-Velocity-v0 --checkpoint logs/rsl_rl/rllab_g1_velocity/<시각>/model_1499.pt --num_envs 32
python scripts/play_isaaclab.py --task RLLab-G1-Velocity-v0 --checkpoint <경로> --video --video_length 300 --headless
```

재생 스크립트는 정책을 JIT와 ONNX로 함께 내보내므로, 시뮬레이터 밖에서 추론만 따로 돌릴 때 그 파일을 씁니다.

CPU 검증에서는 같은 PPO 계산을 numpy로 옮겼습니다. 평균과 표준편차의 기울기를 수치 미분과 대조해 1e-5 안에서 일치하는지 확인하고, GAE 합을 손으로 계산한 값과 비교합니다.

| 과제 | 학습 전 | 학습 후 | 정책 크기 |
| --- | --- | --- | --- |
| 카트-폴 (에피소드 길이) | 18.2 스텝 | 500 스텝 | 9,347 파라미터 |
| 3축 팔 (손끝 오차) | 79.1 mm | 28.0 mm | 9,991 파라미터 |

3축 팔의 성공 기준을 2 cm로 두면 30회 중 15회가 성공합니다. 남은 오차는 액추에이터가 중력에 눌려 처지는 양과 목표 근처에서의 미세 조정 폭이 작은 데서 오므로, 더 좁히려면 액추에이터 강성을 올리거나 목표 근처에서 행동 크기를 줄이는 설정을 씁니다.

## 10. 8단계 지형과 도메인 랜덤화

지형은 `TerrainGenerator`가 격자로 만들고 `TerrainImporter`가 그 격자의 원점을 환경 원점으로 옮깁니다. 난이도는 행 번호로 정해지므로, 학습이 진행되면 로봇을 더 어려운 행으로 보내는 커리큘럼을 붙일 수 있습니다.

```python
from isaaclab.terrains import HfPyramidSlopedTerrainCfg, TerrainGeneratorCfg, TerrainImporterCfg

terrain = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
        size=(8.0, 8.0), num_rows=8, num_cols=8, curriculum=True,
        sub_terrains={"slope": HfPyramidSlopedTerrainCfg(proportion=0.4, slope_range=(0.0, 0.4))},
    ),
)
```

도메인 랜덤화는 이벤트 매니저가 맡습니다. 질량은 `startup`에서 한 번, 마찰은 재질 버킷을 나눠 `startup`에서, 밀치기는 `interval`로 학습 중 계속 겁니다. 폭을 한 번에 넓히면 학습이 무너지므로, 회차에 따라 0에서 1로 키우는 스케줄을 함께 둡니다.

| 항목 | 함수 | 인자 |
| --- | --- | --- |
| 질량 | `randomize_rigid_body_mass` | `mass_distribution_params`, `operation="add"` |
| 마찰 | `randomize_rigid_body_material` | `static_friction_range`, `num_buckets=64`, `make_consistent=True` |
| 밀치기 | `push_robot` | `velocity_range`, `interval_range_s` |
| 자세 | `reset_root_state_uniform` | `pose_range`, `velocity_range` |

CPU 검증에서는 지형 격자를 64 m × 32 m(0.1 m 간격)로 만들고 난이도가 0에서 1로 오르는지, 경사가 설정한 25도를 넘지 않는지, 커리큘럼이 행 범위를 벗어나지 않는지 확인했습니다. 랜덤화는 질량 배율 0.8–1.25, 마찰 0.6–1.2, 밀치기 0.2–0.8 m/s 구간에서 표본을 뽑고, 폭 확장 스케줄이 0 → 0.5 → 1.0으로 넓어지는 것을 확인합니다.

| 난이도 행 | 최대 경사 | 최대 높이 |
| --- | --- | --- |
| 0 | 0.0도 | 0.00 m |
| 3 | 10.71도 | 0.60 m |
| 7 | 25.0도 | 0.60 m |

## 11. 9단계 G1 서기·보행

Unitree G1 과제는 `Isaac-Velocity-Flat-G1-v0`(평지)와 `Isaac-Velocity-Rough-G1-v0`(거친 지형)로 등록되어 있고, 로봇 자산은 `isaaclab_assets`의 `G1_MINIMAL_CFG`를 씁니다. 관절 이름 규칙은 `hip_yaw_joint`, `knee_joint`, `ankle_pitch_joint`처럼 부위와 축이 붙어 있어, 보상에서 정규식으로 묶어 지정합니다.

| 보상 항목 | 함수 | 역할 |
| --- | --- | --- |
| 선속도 추종 | `track_lin_vel_xy_yaw_frame_exp` | 명령한 평면 속도를 yaw 좌표에서 따라감 |
| 각속도 추종 | `track_ang_vel_z_world_exp` | 회전 명령 추종 |
| 발 공중 보상 | `feet_air_time_positive_biped` | 발을 들어 올린 스텝에 보상 |
| 발 미끄러짐 | `feet_slide` | 접지 중 이동을 감점 |
| 관절 편차 | `joint_deviation_l1` | 팔·허리·손가락이 기본 자세에서 벗어난 만큼 감점 |
| 관절 한계 | `joint_pos_limits` | 한계 근처를 감점 |
| 자세 | `flat_orientation_l2` | 몸통 기울기를 감점 |
| 행동 변화 | `action_rate_l2` | 급격한 명령 변화를 감점 |
| 토크 | `dof_torques_l2` | 큰 토크를 감점 |

서기 과제는 같은 설정에서 속도 명령을 0으로 고정하고 발 공중 보상을 끈 변형입니다. 밀치기 이벤트를 `interval`로 되살려 1–2.5 s 간격으로 몸통에 속도 변화를 주고, 정책은 넘어지지 않고 제자리를 지키는 법을 배웁니다. 재생용 설정에서는 환경 수를 16으로 줄이고 관측 잡음을 끕니다.

G1이 무작위 행동으로 휘청이는 모습에서 시작해 [G1 서기: 무작위 행동](https://www.youtube.com/watch?v=rmdlyH5Rtko), 서기 정책이 버티는 모습 [G1 서기: 정책 재생](https://www.youtube.com/watch?v=1gF5ss-40_Q), 무작위 정책과 학습 정책을 나란히 둔 [G1 서기: 정책 비교](https://www.youtube.com/watch?v=ad_x8dXUa9E), 그리고 걸음이 나오기 시작한 [G1 보행](https://www.youtube.com/watch?v=U2lO3hKoz20) 순서로 이어집니다.

CPU 검증에서는 관측을 중력 방향 3 + 각속도 3 + 선속도 3 + 높이 1 + 관절 6 + 관절 속도 6 + 위상 2의 24차원으로 두고, 발목 목표를 기울기·각속도·전진 속도 세 항으로 만드는 자세 피드백 정책을 썼습니다.

| 밀치기 크기 | 1000 스텝 생존 | 평균 기울기 |
| --- | --- | --- |
| ±0.6 m/s | 28/32 | 0.75도 |
| ±0.8 m/s | 8/32 | 0.83도 |

보행 위상은 sin·cos 두 값으로 관측에 들어가고, 위상에 맞춰 좌우 무릎을 반대로 조금씩 굽히면 접지력이 한쪽으로 옮겨 갑니다. 위상 sin 값과 좌우 발 접지력 차이의 상관계수는 −0.496이었고, 이는 위상이 접지 분배와 실제로 맞물려 움직인다는 뜻입니다.

## 12. 10단계 URDF·USD·ROS 2·Sim-to-Real

Isaac Lab은 URDF를 실행 중에 읽지 않으므로, 한 번 USD로 변환해 `ArticulationCfg`의 `usd_path`로 넣습니다. 변환은 저장소의 `scripts/tools/convert_urdf.py`가 맡고, 고정 조인트를 합칠지, 관절 드라이브 강성과 댐핑을 얼마로 둘지 인자로 정합니다.

```bash
./isaaclab.sh -p scripts/tools/convert_urdf.py assets/rl_lab_arm3.urdf assets/rl_lab_arm3.usd \
    --merge-joints --joint-stiffness 400 --joint-damping 40 --joint-target-type position
```

변환 전에 원본 URDF가 의도한 기구와 맞는지 CPU에서 확인했습니다. 링크 4개, 회전 관절 3개, 관절 축 y, 한계 ±2.6/±2.4이고, 무작위 관절각 100개에서 URDF 손끝과 MuJoCo 장면의 손끝이 최대 오차 0.00e+00 m로 일치했습니다. 질량도 6.00 kg로 같습니다.

```bash
python scripts/check_urdf_asset.py
```

ROS 2로 넘길 때는 `isaacsim.ros2.bridge` 확장을 켜고 OmniGraph에서 퍼블리셔와 서브스크라이버를 붙입니다. 시뮬레이션 시계(`ROS2PublishClock`), 관절 상태(`ROS2PublishJointState`), 명령 수신(`ROS2SubscribeTwist`)이 기본 묶음이고, 도메인 ID와 QoS를 실물과 맞추지 않으면 메시지가 보이지 않습니다.

Sim-to-Real로 넘어갈 때는 시뮬레이션과 실물의 차이를 다음 순서로 좁힙니다.

| 차이 | 확인 방법 | 맞추는 곳 |
| --- | --- | --- |
| 액추에이터 응답 | 같은 계단 명령의 상승 곡선 비교 | `stiffness`, `damping`, 감속비 |
| 지연 | 명령 기록과 실제 관절각의 시차 | 제어 주기, 통신 주기 |
| 마찰·질량 | 같은 자세에서 정착 상태와 처짐 비교 | `randomize_rigid_body_material`, `randomize_rigid_body_mass` |
| 센서 잡음 | 정지 상태 분산 | 관측 잡음, 필터 |
| 안전 | 넘어짐·과전류 한계 | 토크 한계, 비상 정지, 지지대 |

## 13. 실행 순서 (이 환경에서 바로 실행)

파이썬 3.10 이상과 `mujoco` 3.2 이상이면 검증 코드가 그대로 돕니다.

```bash
pip install -e .
python -m unittest discover -s tests -v
python scripts/verify_rl_basics.py
python scripts/verify_workspace.py
```

`verify_rl_basics.py`는 카트-폴과 3축 팔 학습, 역기구학 파지·적재, 휴머노이드 서기, LiDAR 회피 주행, 지형·랜덤화 표본, 센서 화면을 차례로 돌리고 결과를 `reports/verify_rl_basics.json`에 남깁니다. 그림은 `docs/`에 다시 그려집니다.

```bash
python scripts/make_flow_diagrams.py
python scripts/check_urdf_asset.py
```

각 장면만 따로 보고 싶으면 환경을 직접 불러 관측과 보상을 찍어 볼 수 있습니다.

```python
from rl_lab.envs import BipedStandEnv, ScriptedBalancePolicy

env = BipedStandEnv(num_envs=4, seed=0, max_episode_steps=1000, push_interval_s=(1.0, 2.5))
policy = ScriptedBalancePolicy()
obs = env.reset(seed=2)
for _ in range(1000):
    obs, reward, done, info = env.step(policy.act(obs))
print(env.base_pos_w[:, 2], env.last_reward_terms)
```

## 14. 워크스테이션 실행 명령 모음

이 절의 명령은 Isaac Lab이 설치된 GPU 워크스테이션에서 실행합니다. 1절의 수치가 이 환경에서 돌린 CPU 검증 결과인 것과 달리, 여기 명령은 실제 Isaac Sim 장면에서 학습·재생을 돌립니다.

| 하려는 일 | 명령 |
| --- | --- |
| G1 서기 학습 | `python scripts/train_isaaclab.py --task RLLab-G1-Stand-v0 --num_envs 4096 --headless` |
| G1 보행 학습 | `python scripts/train_isaaclab.py --task RLLab-G1-Velocity-v0 --num_envs 4096 --headless` |
| Franka 파지·적재 학습 | `python scripts/train_isaaclab.py --task RLLab-Franka-PickPlace-v0 --num_envs 2048 --headless --enable_cameras` |
| 정책 재생 | `python scripts/play_isaaclab.py --task RLLab-G1-Stand-v0 --checkpoint <경로> --num_envs 32` |
| 영상 녹화 | `python scripts/play_isaaclab.py --task RLLab-G1-Stand-v0 --checkpoint <경로> --video --video_length 300 --headless` |
| 광선 스캔 주행 | `python scripts/height_scan_nav_isaaclab.py --headless --steps 600` |
| 센서 값 수집 | `python scripts/camera_contact_isaaclab.py --headless --steps 200` |
| URDF → USD | `./isaaclab.sh -p scripts/tools/convert_urdf.py assets/rl_lab_arm3.urdf assets/rl_lab_arm3.usd --merge-joints` |

학습 기록은 저장소 아래 `logs/rsl_rl/<실험 이름>/<시각>/`에 쌓이고, `params/`에 환경·에이전트 설정 YAML이 함께 남아 나중에 같은 조건으로 다시 돌릴 수 있습니다.

## 15. 시험

| 파일 | 확인하는 것 |
| --- | --- |
| `tests/test_mathx.py` | quaternion 곱·회전·왕복, yaw 좌표 속도 변환, 지수 커널 세 지점, 각도 정규화 |
| `tests/test_ppo.py` | 평균·표준편차 기울기의 수치 미분 일치, GAE 손계산 일치, 종료 경계에서 부트스트랩 차단, 표준편차 범위, 저장·불러오기 |
| `tests/test_managers.py` | 보상 `가중치 × dt`, 종료와 `time_out` 분리, 관측 잇기와 잡음, 이벤트 모드별 적용 수, 명령 재샘플 시각, 행동 스케일 |
| `tests/test_ik.py` | 평면 2축 수렴, 감쇠가 특이점 근처 걸음을 줄이는지, 명령 모양 검사, 상대 모드 누적, 야코비안 수치 대조 |
| `tests/test_terrain.py` | 난이도 증가, 격자 모양, 평지 높이 0, 경사 상한, 커리큘럼 범위, 랜덤화 구간과 폭 확장 |
| `tests/test_envs.py` | 관측·행동 규격, 제어 없이 막대가 넘어지는지, 3축 팔 목표 범위, 발 접촉과 서기, 광선 범위, 벽 충돌 판정, 파지·적재 성공 |

```bash
python -m unittest discover -s tests -v
```

정적 점검은 파일 존재, `pyproject.toml`, 파이썬 문법, 금지 표현, Isaac Lab 모듈 경로, README 항목, URDF 대조, 보고서·그림 내용을 봅니다.

```bash
python scripts/verify_workspace.py
```

## 16. 공식 문서 출처

- Isaac Lab 문서(버전 2.3.2): <https://isaac-sim.github.io/IsaacLab/v2.3.2/>
- Isaac Lab 설치: <https://docs.nvidia.com/isaaclab/isaac-lab/installation>
- 환경 서브패키지(`ManagerBasedRLEnv`): <https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.envs.html>
- 컨트롤러(`DifferentialIKController`): <https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.controllers.html>
- 센서(`Camera`, `TiledCamera`, `RayCaster`, `ContactSensor`): <https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.sensors.html>
- 지형(`TerrainImporter`, `TerrainGenerator`): <https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.terrains.html>
- rsl_rl 연동 설정: <https://isaac-sim.github.io/IsaacLab/main/source/api/lab_rl/isaaclab_rl.html>
- 학습·재생 스크립트: <https://isaac-sim.github.io/IsaacLab/v2.3.2/source/overview/reinforcement-learning/rl_existing_scripts.html>
- 등록된 과제 목록(G1 포함): <https://isaac-sim.github.io/IsaacLab/v2.3.0/source/overview/environments.html>
- Isaac Lab 저장소와 URDF 변환 스크립트: <https://github.com/isaac-sim/IsaacLab>
- rsl_rl 설정 표: <https://leggedrobotics.github.io/rsl_rl/guide/configuration.html>
- Isaac Sim 로봇 가져오기(URDF): <https://docs.isaacsim.omniverse.nvidia.com/latest/robot_setup/ext_isaacsim_asset_importer_urdf.html>
- MuJoCo XML 참조: <https://mujoco.readthedocs.io/en/stable/XMLreference.html>
- MuJoCo 파이썬 바인딩: <https://mujoco.readthedocs.io/en/stable/python.html>
# isaaclab-robotics-rl
