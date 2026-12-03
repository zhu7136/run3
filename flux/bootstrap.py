"""Flux gm-run entry: bounded setup + child training, no implicit pip/network.

Example: gm-run run3/flux/bootstrap.py --mode smoke
The hard limit covers this worker process, NOT platform queue/clone/release time.
No Flux or GitHub credentials are needed by this code.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
ASSET_COMMIT = 'cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('smoke', 'train'), default='smoke')
    parser.add_argument('--hard_seconds', type=int, default=1800)
    parser.add_argument('--soft_seconds', type=int, default=1200)
    parser.add_argument('--num_envs', type=int, default=None)
    parser.add_argument('--iterations', type=int, default=None)
    parser.add_argument('--resume_sha256', default=None)
    parser.add_argument('--resume_root', default='resume_input')
    parser.add_argument('--explicit_entropy_decay', action='store_true')
    parser.add_argument('--straight_profile', choices=('baseline', 'yaw_tight'), default='baseline')
    args = parser.parse_args()
    if args.hard_seconds < 300 or not 1 <= args.soft_seconds <= args.hard_seconds - 180:
        raise ValueError('Require >=300 hard seconds and >=180 seconds save/exit reserve')
    started = time.monotonic()
    child = None

    def hard_stop():
        # Bound this worker, including setup/validation, not platform lifecycle.
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        print('RUN3_WORKER_HARD_DEADLINE ' + str(args.hard_seconds), flush=True)
        os._exit(124)

    watchdog = threading.Timer(args.hard_seconds, hard_stop)
    watchdog.daemon = True
    watchdog.start()
    os.chdir(ROOT)
    output = ROOT / 'outputs' / ('run3_' + args.mode)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'intent.json').exists():
        raise RuntimeError('Existing intent: refuse an implicit retry in this worker directory')
    (output / 'intent.json').write_text(json.dumps(vars(args), indent=2))
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError('Expected Python 3.10 from the verified target image')
    for module in ('torch', 'isaaclab', 'isaaclab_rl', 'tensorboard', 'prettytable'):
        if importlib.util.find_spec(module) is None:
            raise RuntimeError(f'Missing {module}; prepare a matching image/dependency bundle before retrying')
    description = ROOT / 'humanoid-description'
    asset = description / 'HU_D04_description/usd/HU_D04_01.usd'
    if not asset.is_file() or asset.stat().st_size < 256:
        raise RuntimeError('Missing robot assets; Flux must pull the pinned Git submodule')
    actual_asset_commit = subprocess.check_output(['git', '-C', str(description), 'rev-parse', 'HEAD'], text=True).strip()
    if actual_asset_commit != ASSET_COMMIT:
        raise RuntimeError('Robot-description revision does not match the pin')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    command = [
        sys.executable, 'scripts/rsl_rl/train.py', '--headless',
        '--task', 'LimX-Oli-31dof-Run3', '--seed', '42',
        '--num_envs', str(args.num_envs or (128 if args.mode == 'smoke' else 2048)),
        '--max_iterations', str(args.iterations or (5 if args.mode == 'smoke' else 10000)),
        '--wall_time_seconds', str(args.soft_seconds), '--save_interval', '50',
        '--logger', 'tensorboard', '--note', 'run3_' + args.mode,
    ]
    if int(command[command.index('--num_envs') + 1]) <= 0 or int(command[command.index('--max_iterations') + 1]) <= 0:
        raise ValueError('Positive environment and iteration counts required')
    resume_file = None
    if args.resume_sha256:
        if args.mode != 'train':
            raise ValueError('Resume is supported only in train mode')
        mount = (ROOT / args.resume_root).resolve()
        if not mount.is_relative_to(ROOT) or not mount.is_dir():
            raise RuntimeError('Expected checkpoint mount directory is absent')
        candidates = [p for p in mount.rglob('*.pt') if p.is_file() and sha256(p) == args.resume_sha256]
        if len(candidates) != 1:
            raise RuntimeError('Expected exactly one mounted checkpoint with the trusted SHA-256')
        resume_file = candidates[0]
        command += ['--run3_resume_file', str(resume_file), '--run3_resume_sha256', args.resume_sha256]
        print('RUN3_RESUME_INPUT ' + json.dumps({'sha256': args.resume_sha256, 'bytes': resume_file.stat().st_size}), flush=True)
    if args.explicit_entropy_decay:
        command += ['--run3_explicit_entropy_decay']
    command += ['--run3_straight_profile', args.straight_profile]
    print('RUN3_START ' + json.dumps({'commit': commit, 'asset_commit': actual_asset_commit, 'command': command, 'worker_hard_seconds': args.hard_seconds}), flush=True)
    env = os.environ.copy()
    # Do not pass personal service tokens down into the training process.
    for name in ('flux', 'github', 'FLUX_API_KEY', 'GITHUB_TOKEN', 'GH_TOKEN', 'WANDB_API_KEY', 'OPENAI_API_KEY'):
        env.pop(name, None)
    child = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)

    old = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    remaining = args.hard_seconds - (time.monotonic() - started) - 60
    try:
        code = child.wait(timeout=max(1, remaining))
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
        raise RuntimeError('Worker hard deadline: training did not finish within the bound')
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)
    if code or interrupted:
        raise RuntimeError(f'Training child failed/interrupted: exit={code}, interrupted={interrupted}')
    if resume_file and sha256(resume_file) != args.resume_sha256:
        raise RuntimeError('Input checkpoint changed during training')
    logs = ROOT / 'logs/rsl_rl' / ('run3_' + args.mode)
    completions = list(logs.glob('*/run3_completion.json'))
    if len(completions) != 1:
        raise RuntimeError('Expected exactly one training completion manifest in this fresh worker')
    completion = json.loads(completions[0].read_text())
    expected_updates = int(command[command.index('--max_iterations') + 1])
    if args.mode == 'smoke' and completion['completed_updates'] != expected_updates:
        raise RuntimeError('Smoke did not complete all requested optimizer updates')
    checkpoint = Path(completion['checkpoint'])
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise RuntimeError('No nonempty final checkpoint')
    import torch
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if not state.get('optimizer_state_dict') or 'run3' not in (state.get('infos') or {}):
        raise RuntimeError('Checkpoint lacks optimizer/curriculum state')
    if not all(torch.isfinite(v).all().item() for v in state['model_state_dict'].values()):
        raise RuntimeError('Checkpoint contains non-finite policy parameters')
    manifest = {
        'commit': commit, 'asset_commit': actual_asset_commit,
        'worker_elapsed_seconds': time.monotonic() - started,
        'completion': completion,
        'checkpoint_sha256': sha256(checkpoint),
        'checkpoint_bytes': checkpoint.stat().st_size,
        'remote_persistence_verified': False,
        'evaluation_at_3mps_completed': False,
        'resume_checkpoint_sha256': args.resume_sha256,
        'resume_input_unchanged': bool(resume_file),
        'straight_profile': args.straight_profile,
    }
    (output / 'completion.json').write_text(json.dumps(manifest, indent=2))
    print('RUN3_WORKER_COMPLETE ' + json.dumps(manifest), flush=True)
    print('Remote model upload/download and reload still require independent verification.', flush=True)
    watchdog.cancel()


if __name__ == '__main__':
    run()