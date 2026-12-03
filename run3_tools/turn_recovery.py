"""Explicit, opt-in turn-command distribution recovery and runtime input audit."""


def apply_turn_recovery(cfg, enabled, task, straight_profile):
    if not enabled:
        return {'enabled': False}
    if task != 'LimX-Oli-31dof-Run3' or straight_profile != 'yaw_tight':
        raise ValueError('Turn recovery requires Run3 and unchanged yaw-tight reward profile')
    cmd = cfg.commands.base_velocity
    if cmd.heading_command or cmd.rel_heading_envs != 0. or tuple(cmd.ranges.ang_vel_z) != (0., 0.):
        raise ValueError('Unexpected starting command semantics')
    if tuple(cmd.ranges.lin_vel_y) != (0., 0.) or cfg.rewards.track_ang_vel_z_exp.params['std'] != .2:
        raise ValueError('Expected zero lateral command and already-applied yaw-tight reward')
    cmd.ranges.ang_vel_z = (-.3, .3)
    return {'enabled': True, 'only_changed_training_field': 'commands.base_velocity.ranges.ang_vel_z',
            'previous': [0., 0.], 'new': [-.3, .3],
            'no_new_observation_or_network_dimensions': True,
            'reward_and_optimizer_settings_unchanged': True}


def install_command_audit(env):
    """Verify exact command values in the actual returned510-dim policy history.

    Order is verified against registered observation terms. No re-computation of
    noisy observations or modification of history is performed by this audit.
    """
    import torch
    base = env.unwrapped
    terms = list(base.observation_manager.active_terms['policy'])
    assert terms == ['base_ang_vel', 'projected_gravity', 'velocity_commands', 'joint_pos', 'joint_vel', 'actions'], terms
    assert env.num_obs == 102 and env.num_obs_hist == 5
    state = {'steps_checked': 0, 'returned_observation_dimensions': 510,
             'command_columns_current_frame': [6, 7, 8], 'max_abs_yaw_command_seen': 0.,
             'min_yaw_command_seen': 0., 'max_yaw_command_seen': 0.}
    base._run3_command_input_audit = state
    original = env.step
    def audited_step(actions):
        result = original(actions)
        obs = result[0]
        command = base.command_manager.get_command('base_velocity')
        assert obs.shape == (base.num_envs, 510)
        assert torch.allclose(obs[:, 6:9], command, atol=1e-6, rtol=0), 'Commands absent from actual policy input'
        state['steps_checked'] += 1
        state['max_abs_yaw_command_seen'] = max(state['max_abs_yaw_command_seen'], float(command[:, 2].abs().max()))
        state['min_yaw_command_seen'] = min(state['min_yaw_command_seen'], float(command[:, 2].min()))
        state['max_yaw_command_seen'] = max(state['max_yaw_command_seen'], float(command[:, 2].max()))
        if state['steps_checked'] == 1:
            print('TURN_COMMAND_POLICY_INPUT_VERIFIED', state, flush=True)
        return result
    env.step = audited_step
    return state