"""Opt-in one-factor straightness ablation; independent of Isaac imports.

This is a training-reward change, NOT a controller fix or a trained policy.
It deliberately leaves command semantics, observations and deployment intact.
"""
import math

PROFILES = ('baseline', 'yaw_tight')


def apply_straight_profile(env_cfg, profile, task):
    if profile not in PROFILES:
        raise ValueError(f'Unknown straightness profile: {profile}')
    if profile == 'baseline':
        return {'profile': profile, 'applied': False}
    if task != 'LimX-Oli-31dof-Run3':
        raise ValueError('Straightness reward ablation is restricted to the training Run3 task')
    cmd = env_cfg.commands.base_velocity
    if (cmd.heading_command or cmd.rel_heading_envs != 0.0 or
            tuple(cmd.ranges.ang_vel_z) != (0.0, 0.0) or
            tuple(cmd.ranges.lin_vel_y) != (0.0, 0.0)):
        raise ValueError('Expected unchanged zero-yaw/zero-lateral command semantics')
    term = env_cfg.rewards.track_ang_vel_z_exp
    old = term.params
    if (not math.isclose(term.weight, 2.0) or
            not math.isclose(old.get('std', float('nan')), 0.5) or
            old.get('command_name') != 'base_velocity'):
        raise ValueError('Expected verified baseline angular reward weight=2/std=0.5')
    # Copy-on-write: never mutate shared base class parameter dictionaries.
    term.params = {**old, 'std': 0.2}
    return {'profile': profile, 'applied': True,
            'only_changed_field': 'rewards.track_ang_vel_z_exp.params.std',
            'previous_value': 0.5, 'new_value': 0.2,
            'weight_unchanged': 2.0,
            'no_new_heading_feedback_or_observation': True}