"""Experimental straight-line speed curriculum, not a claim of running ability.

Keeps the original robot, timestep, actuators, randomization and observation
interface. The shorter gait period is a hypothesis requiring simulation tests.
"""
import importlib

import torch
from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils import configclass

from run3_tools.curriculum import SpeedCurriculum

BaseCfg = importlib.import_module(
    'limx_rl_forge.tasks.locomotion.robots.oli.31dof.velocity_env_cfg'
).VelocityEnvCfg


def velocity_course(env, env_ids):
    """Called before reward buffers are reset (Isaac Lab v2.0.0).

    A successful episode must survive the full horizon with high time-integrated
    xy tracking reward. This is a promotion heuristic, not the final 3 m/s test.
    """
    if not hasattr(env, '_run3_course'):
        env._run3_course = SpeedCurriculum()
    state = env._run3_course
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    step = int(env.common_step_counter)
    if ids.numel() and step > 0:
        length = env.episode_length_buf[ids]
        reward_sum = env.reward_manager._episode_sums['track_lin_vel_xy_exp'][ids]
        weight = env.cfg.rewards.track_lin_vel_xy_exp.weight
        score = reward_sum / (weight * env.max_episode_length_s)
        # At 20 s a timeout is normal; a simultaneous non-timeout termination is
        # still a failure. No early fall can qualify by a low command alone.
        survived = (length >= env.max_episode_length) & ~env.termination_manager.terminated[ids]
        successes = survived & (score >= 0.80)
        state.observe(step, ids.numel(), int(successes.sum().item()))
    term = env.command_manager.get_term('base_velocity')
    term.cfg.ranges.lin_vel_x = state.speed_range
    return {
        'stage': float(state.stage),
        'max_command_mps': state.speed_range[1],
        'last_success_rate': state.last_success_rate,
    }


@configclass
class Run3EnvCfg(BaseCfg):
    def __post_init__(self):
        super().__post_init__()
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = (0.3, 1.0)
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (0.0, 0.0)
        cmd.heading_command = False
        cmd.rel_heading_envs = 0.0
        cmd.rel_standing_envs = 0.0
        cmd.debug_vis = False
        self.curriculum.terrain_levels = None
        self.curriculum.velocity = CurriculumTermCfg(func=velocity_course)
        # Preserve physics and the existing actuator/torque limits.
        self.scene.terrain.terrain_generator.curriculum = False
        self.rewards.gait.params['period'] = 0.6
        self.rewards.gait.params['threshold'] = 0.45


@configclass
class Run3EvalEnvCfg(Run3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 100
        self.curriculum.velocity = None
        self.commands.base_velocity.ranges.lin_vel_x = (3.0, 3.0)
        self.commands.base_velocity.resampling_time_range = (30.0, 30.0)
        self.episode_length_s = 20.0
        # Nominal test still has the inherited reset-time randomization.
        # Remove external impulses only; the remaining randomization is recorded.
        self.events.push_robot = None