"""Separate experimental tasks; the upstream walking tasks remain unchanged."""
import gymnasium as gym

for task_id, cfg in (
    ('LimX-Oli-31dof-Run3', 'Run3EnvCfg'),
    ('LimX-Oli-31dof-Run3-Eval', 'Run3EvalEnvCfg'),
):
    gym.register(
        id=task_id,
        entry_point='isaaclab.envs:ManagerBasedRLEnv',
        disable_env_checker=True,
        kwargs={
            'env_cfg_entry_point': f'{__name__}.config:{cfg}',
            'rsl_rl_cfg_entry_point': 'limx_rl_forge.tasks.locomotion.agents.rsl_rl_ppo_cfg:PPORunnerCfg',
        },
    )