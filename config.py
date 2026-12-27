"""Настройки сети, алгоритма PPO и исходной функции награды PandaPickCube."""

BASE = dict(gripper_box=4., box_target=8., no_floor_collision=.25, robot_target_qpos=.3)
EXPERIMENTS = ("baseline", "half_envs", "box_target_strong", "qpos_strong", "no_floor_collision_x10")


def reward_scales(name):
    scales = BASE.copy()
    if name == "box_target_strong":
        scales["box_target"] = 40.0
    elif name == "qpos_strong":
        scales["robot_target_qpos"] = 30.0
    elif name == "no_floor_collision_x10":
        scales["no_floor_collision"] = 2.5
    return scales


def build_runner_cfg(iters, seed=1, save_interval=50):
    mlp = dict(class_name='rsl_rl.models.mlp_model.MLPModel', hidden_dims=[512, 256, 128],
               activation='elu')
    return dict(seed=seed, num_steps_per_env=40, max_iterations=iters, save_interval=save_interval,
                obs_groups=dict(actor=['state'], critic=['state']),
                actor=dict(**mlp, distribution_cfg=dict(
                    class_name='rsl_rl.modules.distribution.GaussianDistribution', init_std=1.)),
                critic=mlp.copy(), empirical_normalization=True,
                algorithm=dict(class_name='PPO', value_loss_coef=1., use_clipped_value_loss=True,
                               clip_param=.2, entropy_coef=.01, num_learning_epochs=4,
                               num_mini_batches=8, learning_rate=.001, schedule='adaptive',
                               gamma=.97, lam=.95, desired_kl=.01, max_grad_norm=1.))
