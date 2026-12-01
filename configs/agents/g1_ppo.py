"""G1 과제용 rsl_rl PPO 설정.

``RslRlOnPolicyRunnerCfg``에 정책망 크기와 PPO 하이퍼파라미터를 담습니다. 항목 이름은
rsl_rl 문서의 표와 같고, Isaac Lab의 G1 보행 설정에서 쓰는 값(24스텝 롤아웃,
5에폭 갱신, 적응 학습률)을 따랐습니다.

    from configs.agents.g1_ppo import G1StandPPORunnerCfg
    agent_cfg = G1StandPPORunnerCfg()
"""

from __future__ import annotations

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class G1PPOBase(RslRlOnPolicyRunnerCfg):
    """G1 계열 과제가 공유하는 설정."""

    seed = 42
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class G1StandPPORunnerCfg(G1PPOBase):
    """서기 과제용: 에피소드가 짧아 반복을 줄이고 관측 정규화를 켭니다."""

    experiment_name = "rllab_g1_stand"
    max_iterations = 300
    save_interval = 25


@configclass
class G1VelocityPPORunnerCfg(G1PPOBase):
    """보행 과제용: 큰 병렬 환경에 맞춘 기본 설정."""

    experiment_name = "rllab_g1_velocity"
