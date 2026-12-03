"""Default dry-run. --execute is an explicit future worker action, NOT a Flux submitter."""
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
import zipfile

from evaluate import SHA, ASSET
from log_archive import emit_archive


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--execute', action='store_true')
    p.add_argument('--repo_root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--checkpoint_root', type=Path, default=Path('resume_input'))
    p.add_argument('--output', type=Path, default=Path('outputs/run3_eval'))
    args = p.parse_args()
    plan = {'status': 'prepared_not_launched', 'execute': args.execute,
        'gpu': '1x4090D24GB', 'seeds': [42, 43, 44], 'environments_per_seed': 100,
        'first_episodes_total': 300, 'episode_seconds': 20, 'per_seed_child_wall_limit_seconds': 240,
        'worker_hard_seconds': 900, 'automatic_retries': 0, 'train': False,
        'checkpoint_sha256': SHA, 'asset_revision': ASSET}
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return
    started = time.monotonic()
    child = None
    def hard_stop():
        # Only this supervisor's own evaluation process group; no infrastructure probing.
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        print('EVAL_HARD_DEADLINE_900_SECONDS', flush=True)
        os._exit(124)
    watchdog = threading.Timer(900., hard_stop)
    watchdog.daemon = True
    watchdog.start()
    root = args.repo_root.resolve()
    bundle = Path(__file__).resolve().parent
    manifest = json.loads((bundle/'manifest.json').read_text())
    for rel, digest in manifest['bundle_sha256'].items():
        assert hashlib.sha256((bundle/rel).read_bytes()).hexdigest() == digest, ('Bundle changed', rel)
    for rel, digest in manifest['training_source_sha256'].items():
        assert hashlib.sha256((root/rel).read_bytes()).hexdigest() == digest, ('Training source changed', rel)
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError('Use verified IsaacLab2.0/IsaacSim4.5 Python3.10 image')
    for name in ['torch', 'isaaclab', 'numpy']:
        if importlib.util.find_spec(name) is None:
            raise RuntimeError('Missing dependency: '+name)
    assets = root/'humanoid-description'
    actual = subprocess.check_output(['git', '-C', str(assets), 'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    assert actual == ASSET, 'Unexpected robot asset revision'
    assert (assets/'HU_D04_description/usd/HU_D04_01.usd').stat().st_size > 256
    mount = (root/args.checkpoint_root).resolve()
    assert mount.is_relative_to(root) and mount.is_dir(), 'Missing expected checkpoint mount'
    checkpoints = [f for f in mount.rglob('*.pt') if f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest() == SHA]
    assert len(checkpoints) == 1, 'Expected exactly one checkpoint matching trusted SHA'
    checkpoint = checkpoints[0]
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    print('EVAL_PREFLIGHT_VERIFIED', json.dumps({'code_commit': commit, 'asset_commit': actual,
        'checkpoint_sha256': SHA, 'checkpoint_bytes': checkpoint.stat().st_size,
        'no_training': True, 'worker_hard_seconds': 900}), flush=True)
    output = (root/args.output).resolve()
    assert output.is_relative_to(root)
    output.mkdir(parents=True, exist_ok=False)
    (output/'intent.json').write_text(json.dumps(plan, indent=2))
    env = os.environ.copy()
    # No service credentials in evaluation children. This worker has no outbound upload code.
    for name in ['flux', 'github', 'FLUX_API_KEY', 'GITHUB_TOKEN', 'GH_TOKEN', 'WANDB_API_KEY', 'OPENAI_API_KEY']:
        env.pop(name, None)
    def interrupt(signum, frame):
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        raise KeyboardInterrupt('Evaluation interrupted')
    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, interrupt)
    summaries = []
    try:
        for seed in plan['seeds']:
            remaining = min(240., 900. - (time.monotonic()-started) - 60.)
            if remaining < 30:
                raise RuntimeError('Worker time reserve exhausted; do not retry')
            command = [sys.executable, str(bundle/'evaluate.py'), '--execute', '--repo_root', str(root),
                '--checkpoint', str(checkpoint), '--output', str(output/f'seed-{seed}'),
                '--seed', str(seed), '--num_envs', '100', '--wall_seconds', str(remaining)]
            print('EVAL_SEED_START', json.dumps({'seed': seed, 'wall_limit_seconds': remaining}), flush=True)
            with (output/f'seed-{seed}.log').open('w') as log:
                child = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = child.wait(timeout=remaining+15)
                except subprocess.TimeoutExpired:
                    raise RuntimeError('Child wall limit reached; no automatic retry')
            if code:
                raise RuntimeError(f'Evaluation seed{seed} failed; inspect retained log, no retry')
            summaries.append(json.loads((output/f'seed-{seed}/summary.json').read_text()))
            print('EVAL_SEED_COMPLETE', json.dumps({k:summaries[-1][k] for k in [
                'seed', 'first_episodes_finished', 'survived_horizon', 'proposed_straight_speed_gate_passes',
                'mean_vx_body_survivors_only']}), flush=True)
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == SHA
        result = {'status': 'completed', 'input_checkpoint_unchanged': True, 'no_training_updates': True,
            'remote_persistence_verified': False, 'worker_seconds': time.monotonic()-started,
            'total_first_episodes': sum(x['first_episodes_finished'] for x in summaries), 'seeds': summaries}
        (output/'completion.json').write_text(json.dumps(result, indent=2))
        print('EVAL_WORKER_COMPLETE', json.dumps({k:v for k,v in result.items() if k!='seeds'}), flush=True)
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
        # Packaging local results does NOT establish remote durability.
        archive = output/'evaluation-results.zip'
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(output.rglob('*')):
                if f.is_file() and f != archive:
                    z.write(f, str(f.relative_to(output)))
        print('EVAL_LOCAL_ARCHIVE', json.dumps({'bytes': archive.stat().st_size,
            'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(), 'remote_persistence_verified': False}), flush=True)
        # Platform complete-log download has been verified independently before submission.
        # The consumer must check chunk sequence/length/SHA; printing is NOT remote verification.
        emit_archive(archive.read_bytes())


if __name__ == '__main__':
    main()