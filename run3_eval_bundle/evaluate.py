"""Training-side IsaacLab first-episode evaluation. Opt-in; never trains or submits jobs."""
import argparse
import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

SHA = '7980657b7aa9808c639ee1847dd4cf5b7249dd933bfd8da4ce7ba6b2032fb7d7'
ASSET = 'cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30'


def load_actor(path, device='cpu'):
    import torch
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA, 'Wrong checkpoint'
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state['iter'] == 7489
    layers = []
    for i, (a, b) in enumerate(zip([510, 512, 256, 128], [512, 256, 128, 31])):
        layers.append(torch.nn.Linear(a, b))
        if i < 3:
            layers.append(torch.nn.ELU())
    model = torch.nn.Sequential(*layers)
    weights = {k.removeprefix('actor.'): v for k, v in state['model_state_dict'].items() if k.startswith('actor.')}
    model.load_state_dict(weights, strict=True)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--execute', action='store_true', help='Required before any simulator/CUDA initialization')
    p.add_argument('--repo_root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_envs', type=int, default=100)
    p.add_argument('--wall_seconds', type=float, default=240.)
    args = p.parse_args()
    actor = load_actor(args.checkpoint)  # CPU-only hash and strict actor verification.
    if not args.execute:
        print(json.dumps({'status': 'cpu_checkpoint_verified_no_simulator_started', 'checkpoint_sha256': SHA}))
        return
    started = time.monotonic()
    if not 1 <= args.num_envs <= 100 or not 1 <= args.wall_seconds <= 240:
        raise ValueError('Preparation budget allows at most100envs and240seconds per seed')
    root = args.repo_root.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(root / 'scripts/rsl_rl'), str(root), str(root / 'source/limx_rl_forge')]
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device='cuda:0').app
    env = None
    try:
        import gymnasium as gym
        import numpy as np
        import torch
        import limx_rl_forge.tasks  # registers only existing tasks; no training runner
        from isaaclab_tasks.utils import parse_env_cfg
        from wrappers import LimxDrlEnvWrapper
        from metrics import FirstEpisodeMetrics
        cfg = parse_env_cfg('LimX-Oli-31dof-Run3', device='cuda:0', num_envs=args.num_envs)
        cfg.seed = args.seed
        # Preserve training terrain, physics, observation corruption, reset/startup/interval events.
        # Only remove curricula and fix commands; no deployment history or head permutation.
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
        base = env.unwrapped
        robot = base.scene['robot']
        sensor = base.scene['contact_forces']
        names = importlib.import_module('limx_rl_forge.tasks.locomotion.robots.oli.31dof.velocity_env_cfg').JOINT_NAMES
        joint_ids = [robot.joint_names.index(n) for n in names]
        foot_ids = [sensor.body_names.index(n) for n in ['left_ankle_roll_link', 'right_ankle_roll_link']]
        def cpu(x):
            return x.detach().cpu().numpy().copy()
        # Read actuator buffers directly: implicit torque data fields may be zero in some versions.
        actuator_map = []
        for name in names:
            matches = [(a, a.joint_names.index(name)) for a in robot.actuators.values() if name in a.joint_names]
            assert len(matches) == 1, ('Actuator coverage', name)
            actuator_map.append(matches[0])
        def efforts(field):
            return cpu(torch.stack([getattr(a, field)[:, i] for a, i in actuator_map], dim=1))
        collector = FirstEpisodeMetrics(cpu(robot.data.root_pos_w), cpu(robot.data.root_quat_w), names, base.step_dt)
        original_compute = base.termination_manager.compute
        traces = []
        steps = 0
        def capture_before_reset(*a, **kw):
            done = original_compute(*a, **kw)
            assert torch.allclose(base.command_manager.get_command('base_velocity'), torch.tensor([3., 0., 0.], device=base.device).expand(base.num_envs, -1))
            term = base.termination_manager
            terms = {int(i): [n for n, values in term.get_active_iterable_terms(int(i)) if any(values)]
                     for i in torch.nonzero(done & torch.as_tensor(collector.active, device=base.device), as_tuple=False).flatten().tolist()}
            sample = {'position': cpu(robot.data.root_pos_w), 'quat': cpu(robot.data.root_quat_w),
                'velocity_body': cpu(robot.data.root_lin_vel_b), 'velocity_world': cpu(robot.data.root_lin_vel_w),
                'elapsed': cpu(base.episode_length_buf) * base.step_dt,
                'terminated': cpu(term.terminated), 'timeout': cpu(term.time_outs),
                'termination_terms': terms,
                'foot_contact': cpu(torch.linalg.vector_norm(sensor.data.net_forces_w[:, foot_ids], dim=-1) > 5.),
                'computed_torque_estimate': efforts('computed_effort'),
                'applied_torque_estimate': efforts('applied_effort'), 'effort_limit': efforts('effort_limit')}
            active_before = collector.active.copy()
            collector.update(sample)
            if steps % 10 == 0 or bool(done.any()):
                m = min(8, base.num_envs)
                trace = {k: np.asarray(v)[:m].copy() for k, v in sample.items() if k != 'termination_terms'}
                trace.update(active_first_episode=active_before[:m], joint_q=cpu(robot.data.joint_pos[:, joint_ids])[:m],
                    joint_dq=cpu(robot.data.joint_vel[:, joint_ids])[:m], actions=cpu(base.action_manager.action)[:m],
                    foot_force_normal_w=cpu(sensor.data.net_forces_w[:, foot_ids])[:m])
                traces.append(trace)
            return done
        base.termination_manager.compute = capture_before_reset
        actor.to(base.device)
        obs, _ = env.get_observations()
        assert obs.shape == (args.num_envs, 510) and torch.count_nonzero(obs) == 0
        weights_before = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        stop_reason = 'all_first_episodes_finished'
        with torch.inference_mode():
            while collector.active.any():
                if not app.is_running() or time.monotonic() - started >= args.wall_seconds:
                    stop_reason = 'wall_limit_or_app_stopped'
                    break
                obs, _, _, _ = env.step(actor(obs))
                steps += 1
                if steps % 100 == 0:
                    print('EVAL_HEARTBEAT', json.dumps({'seed': args.seed, 'steps': steps, 'active_first_episodes': int(collector.active.sum())}), flush=True)
        result = collector.summary()
        result.update(seed=args.seed, checkpoint_sha256=SHA, asset_revision=ASSET, stop_reason=stop_reason,
            joint_names=names, dt=base.step_dt, randomization='training events/noise/terrain preserved;fixedcommand and curricula disabled',
            trace_env_ids=list(range(min(8, base.num_envs))), foot_contact_threshold_N=5.,
            no_optimizer_created=True, no_training_updates=True,
            actor_unchanged=all(torch.equal(v.cpu(), weights_before[k]) for k, v in actor.state_dict().items()),
            wall_seconds=time.monotonic()-started, implicit_torque_source='actuator.computed_effort/applied_effort estimates at last physics substep')
        assert result['actor_unchanged']
        if traces:
            np.savez_compressed(args.output/'traces.npz', **{k: np.stack([t[k] for t in traces]) for k in traces[0]})
        (args.output/'summary.json').write_text(json.dumps(result, indent=2))
        (args.output/'effective-config.txt').write_text(str(cfg.to_dict()))
        print('EVAL_RESULT', json.dumps(result), flush=True)
        if result['first_episodes_finished'] != args.num_envs:
            raise RuntimeError('Incomplete first-episode cohort; not a completed evaluation')
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == '__main__':
    main()