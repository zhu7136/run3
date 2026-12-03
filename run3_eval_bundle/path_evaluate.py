"""Frozen-policy native IsaacLab comparison: original heading vs cross-track feedback."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time

SHA = '06b3575a72c277916d0d3e55383a4571debae3868526b65ab782f42b8133df77'
ITERATION = 7986


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--execute', action='store_true')
    p.add_argument('--repo_root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['heading', 'path'], required=True)
    p.add_argument('--seed', type=int, choices=[42, 43, 44], required=True)
    p.add_argument('--wall_seconds', type=float, default=120.)
    args = p.parse_args()
    from turn_actor import load_actor
    actor = load_actor(args.checkpoint, SHA, ITERATION)
    if not args.execute:
        print('PATH_CPU_CHECKPOINT_VERIFIED_NO_GPU', flush=True)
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
        from path_control import PathControlConfig, path_rate_command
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
        cfg.episode_length_s = 20.
        assert cfg.observations.policy.enable_corruption
        env = LimxDrlEnvWrapper(gym.make('LimX-Oli-31dof-Run3', cfg=cfg))
        audit = install_command_audit(env)
        base = env.unwrapped
        robot, sensor = base.scene['robot'], base.scene['contact_forces']
        names = importlib.import_module('limx_rl_forge.tasks.locomotion.robots.oli.31dof.velocity_env_cfg').JOINT_NAMES
        joints = [robot.joint_names.index(n) for n in names]
        feet = [sensor.body_names.index(n) for n in ['left_ankle_roll_link', 'right_ankle_roll_link']]
        def cpu(x):
            return x.detach().cpu().numpy().copy()
        def current_yaw():
            w, x, y, z = robot.data.root_quat_w.unbind(-1)
            return torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        reference, origin = current_yaw().clone(), robot.data.root_pos_w[:, :2].clone()
        initial_reference, initial_origin = cpu(reference), cpu(origin)
        counts = {'resets_checked': 0, 'command_updates': 0, 'position_feedback_checks': 0}
        old_reset = base._reset_idx
        def reset_reference(ids):
            old_reset(ids)
            reference[ids] = current_yaw()[ids]
            origin[ids] = robot.data.root_pos_w[ids, :2]
            assert torch.equal(reference[ids], current_yaw()[ids])
            assert torch.equal(origin[ids], robot.data.root_pos_w[ids, :2])
            counts['resets_checked'] += len(ids)
        base._reset_idx = reset_reference
        old_command = base.command_manager.compute
        last_cross, last_offset = np.zeros(100), np.zeros(100)
        def update_command(*a, **kw):
            old_command(*a, **kw)
            command = base.command_manager.get_command('base_velocity')
            assert torch.allclose(command[:, :2], torch.tensor([3., 0.], device=base.device).expand(100, -1))
            cmd, fields = path_rate_command(cpu(robot.data.root_pos_w[:, :2]), cpu(origin), cpu(current_yaw()), cpu(reference))
            last_cross[:] = fields['cross_track_error_m']
            last_offset[:] = fields['reference_offset_rad'] if args.mode == 'path' else 0.
            if args.mode == 'path':
                command[:, 2] = torch.as_tensor(cmd, device=base.device, dtype=command.dtype)
                assert np.max(np.abs(last_offset)) <= np.deg2rad(10.)+1e-12
                counts['position_feedback_checks'] += 1
            else:
                error = torch.remainder(reference-current_yaw()+torch.pi, 2*torch.pi)-torch.pi
                command[:, 2] = torch.clamp(.5*error, -.2, .2)
            assert torch.isfinite(command).all() and bool((command[:, 2].abs() <= .200001).all())
            counts['command_updates'] += 1
        base.command_manager.compute = update_command
        actuator_map = []
        for name in names:
            matches = [(a, a.joint_names.index(name)) for a in robot.actuators.values() if name in a.joint_names]
            assert len(matches) == 1
            actuator_map.append(matches[0])
        def efforts(field):
            return cpu(torch.stack([getattr(a, field)[:, i] for a, i in actuator_map], dim=1))
        collector = FirstEpisodeMetrics(cpu(robot.data.root_pos_w), cpu(robot.data.root_quat_w), names, base.step_dt, horizon=20.)
        old_termination = base.termination_manager.compute
        traces, steps = [], 0
        def capture(*a, **kw):
            done = old_termination(*a, **kw)
            term, active = base.termination_manager, collector.active.copy()
            terms = {int(i): [n for n, values in term.get_active_iterable_terms(int(i)) if any(values)]
                     for i in torch.nonzero(done & torch.as_tensor(active, device=base.device), as_tuple=False).flatten().tolist()}
            command = cpu(base.command_manager.get_command('base_velocity'))
            assert np.allclose(command[:, :2], [3., 0.]) and np.max(np.abs(command[:, 2])) <= .200001
            sample = {'position': cpu(robot.data.root_pos_w), 'quat': cpu(robot.data.root_quat_w),
                      'velocity_body': cpu(robot.data.root_lin_vel_b), 'velocity_world': cpu(robot.data.root_lin_vel_w),
                      'elapsed': cpu(base.episode_length_buf)*base.step_dt, 'terminated': cpu(term.terminated),
                      'timeout': cpu(term.time_outs), 'termination_terms': terms,
                      'foot_contact': cpu(torch.linalg.vector_norm(sensor.data.net_forces_w[:, feet], dim=-1) > 5.),
                      'computed_torque_estimate': efforts('computed_effort'), 'applied_torque_estimate': efforts('applied_effort'),
                      'effort_limit': efforts('effort_limit')}
            collector.update(sample)
            if steps % 10 == 0 or bool(done.any()):
                trace = {k: np.asarray(v)[:8].copy() for k, v in sample.items()
                         if k not in ['termination_terms', 'computed_torque_estimate', 'applied_torque_estimate', 'effort_limit']}
                trace.update(active_first_episode=active[:8], joint_q=cpu(robot.data.joint_pos[:, joints])[:8],
                             actions=cpu(base.action_manager.action)[:8], command_velocity=command[:8],
                             yaw_reference=cpu(reference)[:8], position_origin_xy=cpu(origin)[:8],
                             command_source_cross_track_m=last_cross[:8].copy(),
                             reference_heading_offset_rad=last_offset[:8].copy())
                traces.append(trace)
            return done
        base.termination_manager.compute = capture
        actor.to(base.device)
        obs, _ = env.get_observations()
        assert obs.shape == (100, 510) and torch.count_nonzero(obs) == 0
        weights = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        with torch.inference_mode():
            while collector.active.any():
                if not app.is_running() or time.monotonic()-started >= args.wall_seconds:
                    raise TimeoutError('Cohort exceeded deadline; no retry')
                previous = len(traces)
                obs, _, _, _ = env.step(actor(obs))
                if len(traces) > previous:
                    traces[-1]['next_policy_observation_commands'] = cpu(obs[:8, 6:9])
                steps += 1
                assert counts['command_updates'] == steps
                if steps % 200 == 0:
                    print('PATH_HEARTBEAT', json.dumps({'mode': args.mode, 'seed': args.seed, 'steps': steps}), flush=True)
        result = collector.summary()
        result.update(mode=args.mode, seed=args.seed, checkpoint_sha256=SHA, checkpoint_iteration=ITERATION,
                      horizon_seconds=20., dt=base.step_dt, heading_reference_initial_rad=initial_reference.tolist(),
                      position_origin_initial_xy=initial_origin.tolist(), control_audit=counts, command_input_audit=audit,
                      controller_config=vars(PathControlConfig()), trace_env_ids=list(range(8)), joint_names=names,
                      actor_unchanged=all(torch.equal(v.cpu(), weights[k]) for k, v in actor.state_dict().items()),
                      no_optimizer_created=True, no_training_updates=True, wall_seconds=time.monotonic()-started,
                      randomization='Training events/noise/terrain retained; velocity/terrain curricula disabled',
                      protocol='path-feedback-v1; simulator position is used, not deployment validation')
        assert result['actor_unchanged'] and result['first_episodes_finished'] == 100
        assert audit['steps_checked'] == steps and counts['resets_checked'] >= 100
        assert counts['position_feedback_checks'] == (steps if args.mode == 'path' else 0)
        np.savez_compressed(args.output/'traces.npz', **{k: np.stack([t[k] for t in traces]) for k in traces[0]})
        (args.output/'summary.json').write_text(json.dumps(result, indent=2))
        (args.output/'effective-config.txt').write_text(str(cfg.to_dict()))
        print('PATH_COHORT_RESULT', json.dumps({k: v for k, v in result.items() if k != 'episodes'}), flush=True)
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == '__main__':
    main()