"""Explicitly separate open/closed-loop evaluation; original evaluator stays frozen."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--execute', action='store_true')
    p.add_argument('--repo_root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['probe', 'open', 'closed'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--wall_seconds', type=float, default=120.)
    p.add_argument('--turn_checkpoint_sha256')
    p.add_argument('--turn_checkpoint_iteration', type=int)
    p.add_argument('--compact_traces', action='store_true')
    args = p.parse_args()
    from paired import verified_actor, MODELS
    if args.turn_checkpoint_sha256:
        from turn_actor import load_actor
        actor = load_actor(args.checkpoint, args.turn_checkpoint_sha256, args.turn_checkpoint_iteration)
        checkpoint_sha = args.turn_checkpoint_sha256
    else:
        actor = verified_actor(args.checkpoint, 'yaw_tight')
        checkpoint_sha = MODELS['yaw_tight']['sha256']
    if not args.execute:
        print('CPU_CHECKPOINT_VERIFIED_NO_GPU')
        return
    assert 1 <= args.wall_seconds <= 120
    started = time.monotonic()
    root = args.repo_root.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(root/'scripts/rsl_rl'), str(root), str(root/'source/limx_rl_forge')]
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device='cuda:0').app
    env = None
    try:
        import gymnasium as gym
        import numpy as np
        import torch
        import limx_rl_forge.tasks
        from isaaclab_tasks.utils import parse_env_cfg
        from wrappers import LimxDrlEnvWrapper
        from metrics import FirstEpisodeMetrics
        from heading_control import probe_verdict
        from run3_tools.turn_recovery import install_command_audit
        cfg = parse_env_cfg('LimX-Oli-31dof-Run3', device='cuda:0', num_envs=100)
        cfg.seed = args.seed
        cfg.curriculum.velocity = None
        cfg.curriculum.terrain_levels = None
        cfg.commands.base_velocity.ranges.lin_vel_x = (3., 3.)
        cfg.commands.base_velocity.ranges.lin_vel_y = (0., 0.)
        cfg.commands.base_velocity.ranges.ang_vel_z = (0., 0.)
        cfg.commands.base_velocity.heading_command = False
        cfg.commands.base_velocity.rel_heading_envs = 0.
        cfg.commands.base_velocity.rel_standing_envs = 0.
        horizon = 4. if args.mode == 'probe' else 20.
        cfg.episode_length_s = horizon
        assert cfg.observations.policy.enable_corruption
        env = LimxDrlEnvWrapper(gym.make('LimX-Oli-31dof-Run3', cfg=cfg))
        command_input_audit = install_command_audit(env)
        base = env.unwrapped
        robot, sensor = base.scene['robot'], base.scene['contact_forces']
        names = importlib.import_module('limx_rl_forge.tasks.locomotion.robots.oli.31dof.velocity_env_cfg').JOINT_NAMES
        joint_ids = [robot.joint_names.index(n) for n in names]
        foot_ids = [sensor.body_names.index(n) for n in ['left_ankle_roll_link', 'right_ankle_roll_link']]
        def cpu(x):
            return x.detach().cpu().numpy().copy()
        def current_yaw():
            w, x, y, z = robot.data.root_quat_w.unbind(-1)
            return torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        reference = current_yaw().clone()
        initial_reference = cpu(reference)
        reset_count = [0]
        original_reset = base._reset_idx
        def reset_and_reference(ids):
            original_reset(ids)
            reference[ids] = current_yaw()[ids]
            assert torch.allclose(reference[ids], current_yaw()[ids])
            reset_count[0] += len(ids)
        base._reset_idx = reset_and_reference
        fixed_probe = torch.where(torch.arange(100, device=base.device) % 2 == 0, .2, -.2)
        command_calls = [0]
        last_error = torch.zeros(100, device=base.device)
        original_compute_command = base.command_manager.compute
        def command_after_compute(*a, **kw):
            original_compute_command(*a, **kw)
            command = base.command_manager.get_command('base_velocity')
            assert torch.allclose(command[:, :2], torch.tensor([3., 0.], device=base.device).expand(100, -1))
            error = torch.remainder(reference-current_yaw()+torch.pi, 2*torch.pi)-torch.pi
            last_error.copy_(error)
            if args.mode == 'closed':
                command[:, 2] = torch.clamp(.5 * error, -.2, .2)
            elif args.mode == 'probe':
                command[:, 2] = fixed_probe
            else:
                assert torch.count_nonzero(command[:, 2]) == 0
            assert torch.isfinite(command).all() and bool((command[:, 2].abs() <= .200001).all())
            command_calls[0] += 1
        # Runs after reset/command resampling, before policy observation computation.
        base.command_manager.compute = command_after_compute
        actuator_map = []
        for name in names:
            matches = [(a, a.joint_names.index(name)) for a in robot.actuators.values() if name in a.joint_names]
            assert len(matches) == 1
            actuator_map.append(matches[0])
        def efforts(field):
            return cpu(torch.stack([getattr(a, field)[:, i] for a, i in actuator_map], dim=1))
        collector = FirstEpisodeMetrics(cpu(robot.data.root_pos_w), cpu(robot.data.root_quat_w), names, base.step_dt, horizon=horizon)
        original_termination = base.termination_manager.compute
        traces, steps = [], 0
        yaw_rate_sum, yaw_rate_count = np.zeros(100), np.zeros(100, dtype=int)
        cmd_count, cmd_saturated = np.zeros(100, dtype=int), np.zeros(100, dtype=int)
        max_command = [0.]
        def capture_before_reset(*a, **kw):
            done = original_termination(*a, **kw)
            command = cpu(base.command_manager.get_command('base_velocity'))
            assert np.allclose(command[:, :2], [3., 0.])
            assert np.isfinite(command).all() and np.max(np.abs(command[:, 2])) <= .200001
            if args.mode == 'open':
                assert np.all(command[:, 2] == 0)
            elif args.mode == 'probe' and steps > 0:
                assert np.allclose(command[:, 2], cpu(fixed_probe))
            term = base.termination_manager
            active = collector.active.copy()
            terms = {int(i): [n for n, values in term.get_active_iterable_terms(int(i)) if any(values)]
                     for i in torch.nonzero(done & torch.as_tensor(active, device=base.device), as_tuple=False).flatten().tolist()}
            sample = {'position': cpu(robot.data.root_pos_w), 'quat': cpu(robot.data.root_quat_w),
                      'velocity_body': cpu(robot.data.root_lin_vel_b), 'velocity_world': cpu(robot.data.root_lin_vel_w),
                      'elapsed': cpu(base.episode_length_buf)*base.step_dt,
                      'terminated': cpu(term.terminated), 'timeout': cpu(term.time_outs), 'termination_terms': terms,
                      'foot_contact': cpu(torch.linalg.vector_norm(sensor.data.net_forces_w[:, foot_ids], dim=-1) > 5.),
                      'computed_torque_estimate': efforts('computed_effort'), 'applied_torque_estimate': efforts('applied_effort'),
                      'effort_limit': efforts('effort_limit')}
            old_yaw = collector.yaw_delta.copy()
            collector.update(sample)
            measured = active & (sample['elapsed'] >= 2.)
            yaw_rate_sum[measured] += ((collector.yaw_delta-old_yaw)/base.step_dt)[measured]
            yaw_rate_count[measured] += 1
            cmd_count[measured] += 1
            cmd_saturated[measured] += (np.abs(command[:, 2]) >= .199999)[measured]
            max_command[0] = max(max_command[0], float(np.max(np.abs(command[active, 2]))) if active.any() else 0.)
            if steps % 10 == 0 or bool(done.any()):
                trace = {k: np.asarray(v)[:8].copy() for k, v in sample.items() if k != 'termination_terms'}
                trace.update(active_first_episode=active[:8], joint_q=cpu(robot.data.joint_pos[:, joint_ids])[:8],
                             joint_dq=cpu(robot.data.joint_vel[:, joint_ids])[:8], actions=cpu(base.action_manager.action)[:8],
                             command_velocity=command[:8], yaw_reference=cpu(reference)[:8],
                             command_source_heading_error=cpu(last_error)[:8])
                if args.compact_traces:
                    for key in ['computed_torque_estimate', 'applied_torque_estimate', 'effort_limit', 'joint_dq']:
                        trace.pop(key)
                traces.append(trace)
            return done
        base.termination_manager.compute = capture_before_reset
        actor.to(base.device)
        obs, _ = env.get_observations()
        assert obs.shape == (100, 510) and torch.count_nonzero(obs) == 0
        weights_before = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        stop_reason = 'all_first_episodes_finished'
        with torch.inference_mode():
            while collector.active.any():
                if not app.is_running() or time.monotonic()-started >= args.wall_seconds:
                    stop_reason = 'wall_limit_or_app_stopped'
                    break
                prior_traces = len(traces)
                obs, _, _, _ = env.step(actor(obs))
                if len(traces) > prior_traces:
                    traces[-1]['next_policy_observation_commands'] = cpu(obs[:8, 6:9])
                steps += 1
                assert command_calls[0] == steps, 'Command hook must execute exactly once per environment step'
                if steps % 200 == 0:
                    print('HEADING_HEARTBEAT', json.dumps({'mode': args.mode, 'seed': args.seed, 'steps': steps,
                                                          'active': int(collector.active.sum())}), flush=True)
        result = collector.summary()
        result.update(mode=args.mode, seed=args.seed, checkpoint_sha256=checkpoint_sha,
                      horizon_seconds=horizon, stop_reason=stop_reason, dt=base.step_dt,
                      heading_reference_initial_rad=initial_reference.tolist(), reference_reset_count=reset_count[0],
                      command_update_calls=command_calls[0], max_abs_yaw_command_rad_s=max_command[0],
                      command_input_audit=command_input_audit,
                      compact_traces=args.compact_traces,
                      command_cap_fraction_per_env=(cmd_saturated/np.maximum(cmd_count, 1)).tolist(),
                      joint_names=names, trace_env_ids=list(range(8)), wall_seconds=time.monotonic()-started,
                      no_optimizer_created=True, no_training_updates=True,
                      actor_unchanged=all(torch.equal(v.cpu(), weights_before[k]) for k, v in actor.state_dict().items()),
                      protocol='Separate heading-control experiment, not original fixed-zero-yaw evaluation',
                      randomization='Training events/noise/terrain preserved; fixed linear velocity and curricula disabled')
        if args.mode == 'probe':
            result['response_smoke'] = probe_verdict(result['episodes'], yaw_rate_sum, yaw_rate_count)
            result.pop('proposed_straight_speed_gate_passes', None)
            for e in result['episodes']:
                e.pop('proposed_straight_speed_gate_pass', None)
        assert result['actor_unchanged']
        if traces:
            np.savez_compressed(args.output/'traces.npz', **{k: np.stack([t[k] for t in traces]) for k in traces[0]})
        (args.output/'summary.json').write_text(json.dumps(result, indent=2))
        (args.output/'effective-config.txt').write_text(str(cfg.to_dict()))
        print('HEADING_RESULT', json.dumps({k: v for k, v in result.items() if k != 'episodes'}), flush=True)
        if result['first_episodes_finished'] != 100:
            raise RuntimeError('Incomplete cohort; no retry')
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == '__main__':
    main()