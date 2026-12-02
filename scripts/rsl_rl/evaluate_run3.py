"""Finite fixed-command test on the first episode of each environment.

This reports tracking separately from flight/contact evidence; video review and
sim2sim checks are still needed before calling a policy a running controller.
Only load checkpoints created by the trusted training pipeline.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'source/limx_rl_forge'), str(ROOT / 'rsl_rl_lib')]

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--sha256', required=True, help='Trusted expected checkpoint hash')
parser.add_argument('--num_envs', type=int, default=100)
parser.add_argument('--seed', type=int, default=2026)
parser.add_argument('--output', default='outputs/eval_run3.json')
parser.add_argument('--video', action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
checkpoint = Path(args.checkpoint).resolve()
if args.num_envs <= 0:
    parser.error('--num_envs must be positive')
h = hashlib.sha256()
with checkpoint.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(block)
if h.hexdigest() != args.sha256:
    parser.error('Checkpoint SHA-256 mismatch')
if args.video:
    args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from rsl_rl.runners import OnPolicyRunner
from wrappers import LimxDrlEnvWrapper
import limx_rl_forge.tasks  # noqa: F401


def main():
    task = 'LimX-Oli-31dof-Run3-Eval'
    cfg = load_cfg_from_registry(task, 'env_cfg_entry_point')
    agent = load_cfg_from_registry(task, 'rsl_rl_cfg_entry_point')
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    if args.device:
        cfg.sim.device = args.device
        agent.device = args.device
    raw = gym.make(task, cfg=cfg, render_mode='rgb_array' if args.video else None)
    if args.video:
        raw = gym.wrappers.RecordVideo(
            raw, video_folder=str(Path(args.output).parent / 'video'),
            step_trigger=lambda step: step == 0,
            video_length=raw.unwrapped.max_episode_length, disable_logger=True,
        )
    env = LimxDrlEnvWrapper(raw)
    try:
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
        runner.load(str(checkpoint), load_optimizer=False)
        policy = runner.get_inference_policy(device=env.device)
        obs, _ = env.get_observations()
        n, device = env.num_envs, env.device
        active = torch.ones(n, dtype=torch.bool, device=device)
        fell = torch.zeros_like(active)
        finished = torch.zeros_like(active)
        steps = torch.zeros(n, device=device)
        count = torch.zeros_like(steps)
        vx_sum, err_sum, flight_sum = (torch.zeros_like(steps) for _ in range(3))
        robot = env.unwrapped.scene['robot']
        sensor = env.unwrapped.scene.sensors['contact_forces']
        feet = [i for i, name in enumerate(sensor.body_names) if 'ankle_roll' in name]
        if len(feet) != 2:
            raise RuntimeError(f'Expected two ankle-roll contact bodies, found {len(feet)}')
        dt = env.unwrapped.step_dt
        horizon = env.unwrapped.max_episode_length
        for _ in range(horizon + 2):
            with torch.inference_mode():
                sample = active & (steps * dt >= 2.0)
                vx = robot.data.root_lin_vel_b[:, 0]
                contact = sensor.data.current_contact_time[:, feet] > 0
                vx_sum[sample] += vx[sample]
                err_sum[sample] += (vx[sample] - 3.0).abs()
                flight_sum[sample] += (~contact.any(dim=1))[sample].float()
                count[sample] += 1
                obs, _, dones, _ = env.step(policy(obs))
                steps[active] += 1
                ended = active & dones.bool()
                failed = ended & env.unwrapped.termination_manager.terminated
                fell |= failed
                finished |= ended & ~failed
                active &= ~ended
            if not active.any():
                break
        mean_vx = vx_sum / count.clamp_min(1)
        mae = err_sum / count.clamp_min(1)
        flight = flight_sum / count.clamp_min(1)
        survived = finished & ~fell
        tracking_pass = survived & (count > 0) & ((mean_vx - 3.0).abs() <= 0.2) & (mae <= 0.3)
        report = {
            'checkpoint': str(checkpoint), 'checkpoint_sha256': args.sha256,
            'seed': args.seed, 'num_episodes': n, 'command_mps': 3.0,
            'episode_seconds': cfg.episode_length_s, 'excluded_startup_seconds': 2.0,
            'non_timeout_termination_rate': fell.float().mean().item(),
            'survival_rate': survived.float().mean().item(),
            'tracking_pass_rate': tracking_pass.float().mean().item(),
            'mean_episode_vx_mps': mean_vx.mean().item(),
            'mean_episode_mae_mps': mae.mean().item(),
            'episodes_with_no_poststartup_samples': int((count == 0).sum().item()),
            'mean_episode_flight_fraction': flight.mean().item(),
            'running_claim_verified': False,
            'notes': 'Mean speed/MAE include failed episodes; no-sample episodes are zero-filled and explicitly counted. Flight fraction alone does not prove running. Inherited reset-time randomization remains enabled.',
            'episodes': [
                {'vx_mps': v, 'mae_mps': e, 'flight_fraction': f, 'survived': bool(s), 'poststartup_samples': int(c)}
                for v, e, f, s, c in zip(mean_vx.tolist(), mae.tolist(), flight.tolist(), survived.tolist(), count.tolist())
            ],
        }
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2))
        print('RUN3_EVAL ' + json.dumps({k: v for k, v in report.items() if k != 'episodes'}), flush=True)
    finally:
        env.close()


try:
    main()
finally:
    app.close()