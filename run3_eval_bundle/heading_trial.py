"""One bounded Flux task: response smoke, then same-checkpoint open/closed comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import zipfile

BUNDLE = Path(__file__).resolve().parent
SHA = 'a693bcbdc3a8b461ed41db8fe4fa64582cc43aa0fdc890bc8f95d9810b92e93b'
PLAN = {'checkpoint_sha256': SHA, 'seeds': [42, 43, 44], 'envs_per_cohort': 100,
        'comparison_modes': ['open', 'closed'], 'episode_seconds': 20,
        'smoke': {'seed': 42, 'episode_seconds': 4, 'positive_negative_yaw_command_rad_s': .2},
        'closed_heading_gain_per_s': .5, 'closed_yaw_command_cap_rad_s': .2,
        'reference': 'Initial yaw captured independently for every episode; updated on reset',
        'worker_hard_seconds': 900, 'per_child_seconds': 120, 'archive_reserve_seconds': 100,
        'automatic_retries': 0, 'training_updates': 0, 'protocol': 'heading-feedback-v1',
        'comparison': 'Same yaw-tight checkpoint; linear command3/0, training disturbances retained',
        'noise_caveat': 'Same seeds, not bitwise-identical trajectories or disturbance schedules after differing resets'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--execute', action='store_true')
    p.add_argument('--repo_root', type=Path, default=BUNDLE.parent)
    p.add_argument('--checkpoint_root', default='resume_input')
    p.add_argument('--output', type=Path, default=BUNDLE.parent/'outputs/heading-trial')
    args = p.parse_args()
    print('HEADING_TRIAL_PLAN', json.dumps(PLAN), flush=True)
    if not args.execute:
        return
    started = time.monotonic()
    child = None
    def hard_stop():
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        print('HEADING_TRIAL_HARD_DEADLINE', flush=True)
        os._exit(124)
    timer = threading.Timer(900., hard_stop)
    timer.daemon = True
    timer.start()
    root = args.repo_root.resolve()
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError('Require previously verified Python3.10 image')
    code_commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    manifest = json.loads((BUNDLE/'manifest.json').read_text())
    for relative, expected in manifest['bundle_sha256'].items():
        assert digest(BUNDLE/relative) == expected, relative
    for relative, expected in manifest['training_source_sha256'].items():
        assert digest(root/relative) == expected, relative
    for relative, expected in json.loads((BUNDLE/'heading_manifest.json').read_text()).items():
        assert digest(root/relative) == expected, relative
    asset = subprocess.check_output(['git', '-C', str(root/'humanoid-description'), 'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    assert asset == 'cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30'
    mount = (root/args.checkpoint_root).resolve()
    assert mount.is_relative_to(root) and mount.is_dir()
    matches = [f for f in mount.rglob('*.pt') if f.is_file() and digest(f) == SHA]
    assert len(matches) == 1, 'Require exactly one hash-matched native Flux candidate mount'
    checkpoint = matches[0]
    from paired import verified_actor
    verified_actor(checkpoint, 'yaw_tight')
    output = args.output.resolve()
    assert output.is_relative_to(root)
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ['flux', 'github', 'FLUX_API_KEY', 'GITHUB_TOKEN', 'GH_TOKEN', 'WANDB_API_KEY', 'OPENAI_API_KEY']:
        env.pop(key, None)
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    summaries, probe, status = [], None, 'incomplete'
    def interrupt(signum, frame):
        raise KeyboardInterrupt('Stop requested; retain partial evidence')
    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, interrupt)
    try:
        cases = [('probe', 42)] + [(mode, seed) for seed in PLAN['seeds'] for mode in PLAN['comparison_modes']]
        for mode, seed in cases:
            remaining = min(120., 900. - (time.monotonic()-started) - 110.)
            if remaining < 45:
                status = 'time_reserve_stop'
                break
            target = output/f'{mode}-seed-{seed}'
            cmd = [sys.executable, str(BUNDLE/'heading_evaluate.py'), '--execute', '--repo_root', str(root),
                   '--checkpoint', str(checkpoint), '--output', str(target), '--mode', mode,
                   '--seed', str(seed), '--wall_seconds', str(remaining)]
            print('HEADING_CHILD_START', json.dumps({'mode': mode, 'seed': seed}), flush=True)
            with (output/f'{mode}-seed-{seed}.log').open('x') as log:
                child = subprocess.Popen(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                code = child.wait(timeout=remaining+10.)
            if code:
                status = 'child_failed_no_retry'
                raise RuntimeError(f'{mode}/{seed} failed; no retry')
            result = json.loads((target/'summary.json').read_text())
            assert result['first_episodes_finished'] == 100 and result['actor_unchanged']
            assert result['checkpoint_sha256'] == SHA and result['no_training_updates']
            if mode == 'probe':
                probe = result
                print('HEADING_RESPONSE_SMOKE', json.dumps(result['response_smoke']), flush=True)
                if not result['response_smoke']['passed']:
                    status = 'response_smoke_failed_comparison_not_run'
                    break
            else:
                summaries.append(result)
                print('HEADING_CHILD_COMPLETE', json.dumps({'mode': mode, 'seed': seed}), flush=True)
        else:
            status = 'completed'
        assert digest(checkpoint) == SHA
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
        result = {'status': status, 'plan': PLAN, 'code_commit': code_commit, 'asset_commit': asset,
                  'response_smoke': probe, 'comparison_cohorts_completed': len(summaries), 'summaries': summaries,
                  'worker_seconds': time.monotonic()-started, 'no_training_updates': True,
                  'remote_persistence_verified': False}
        (output/'completion.json').write_text(json.dumps(result, indent=2))
        archive = output/'heading-evaluation-results.zip'
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(output.rglob('*')):
                if f.is_file() and f != archive:
                    assert f.suffix != '.pt', 'Never emit weights'
                    z.write(f, str(f.relative_to(output)))
        from log_archive import emit_archive
        emit_archive(archive.read_bytes())
        print('HEADING_TRIAL_FINISHED', json.dumps({k: v for k, v in result.items() if k not in ['response_smoke', 'summaries', 'plan']}), flush=True)
        timer.cancel()


if __name__ == '__main__':
    main()