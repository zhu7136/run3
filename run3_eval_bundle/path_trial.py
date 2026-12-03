"""One approved900s Flux evaluation task; frozen actor, six serial cohorts, no retry."""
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
PLAN = {'protocol': 'path-feedback-v1', 'worker_hard_seconds': 900, 'archive_reserve_seconds': 90,
        'training_updates': 0, 'automatic_retries': 0, 'comparison_modes': ['heading', 'path'],
        'seeds': [42, 43, 44], 'envs_per_mode_seed': 100, 'horizon_seconds': 20,
        'heading_gain_per_s': .5, 'yaw_rate_cap_rad_s': .2, 'cross_track_gain_per_s': .5,
        'reference_offset_cap_deg': 10, 'reference_forward_speed_mps': 3.,
        'checkpoint_sha256': '06b3575a72c277916d0d3e55383a4571debae3868526b65ab782f42b8133df77',
        'checkpoint_iteration': 7986, 'authorization_utc': '2026-12-03T16:01:20Z'}


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def may_start_cohort(elapsed):
    # Allocate120s child +10s reaping, while reserving90s archive time.
    return 900.-elapsed-90. >= 130.


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--execute', action='store_true')
    p.add_argument('--repo_root', type=Path, default=BUNDLE.parent)
    p.add_argument('--checkpoint_root', default='resume_input')
    args = p.parse_args()
    print('PATH_TRIAL_PLAN', json.dumps(PLAN), flush=True)
    if not args.execute:
        return
    started, child = time.monotonic(), None
    def terminate_child():
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
    def hard_stop():
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        print('PATH_TRIAL_HARD_DEADLINE', flush=True)
        os._exit(124)
    timer = threading.Timer(900., hard_stop)
    timer.daemon = True
    timer.start()
    root = args.repo_root.resolve()
    assert sys.version_info[:2] == (3, 10)
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    asset = subprocess.check_output(['git', '-C', str(root/'humanoid-description'), 'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    assert asset == 'cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30'
    for f, sha in json.loads((BUNDLE/'path_manifest.json').read_text()).items():
        assert digest(root/f) == sha, f
    frozen = json.loads((BUNDLE/'manifest.json').read_text())
    for group, prefix in [('bundle_sha256', BUNDLE), ('training_source_sha256', root)]:
        for f, sha in frozen[group].items():
            assert digest(prefix/f) == sha, f
    mount = (root/args.checkpoint_root).resolve()
    assert mount.is_relative_to(root) and mount.is_dir()
    matches = [f for f in mount.rglob('*.pt') if f.is_file() and digest(f) == PLAN['checkpoint_sha256']]
    assert len(matches) == 1
    checkpoint = matches[0]
    from turn_actor import load_actor
    load_actor(checkpoint, PLAN['checkpoint_sha256'], PLAN['checkpoint_iteration'])
    output = root/'outputs/path-feedback'
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ['flux', 'github', 'FLUX_API_KEY', 'GH_TOKEN', 'GITHUB_TOKEN', 'WANDB_API_KEY', 'OPENAI_API_KEY']:
        env.pop(key, None)
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    summaries, status, error_type = [], 'incomplete', None
    def interrupt(signum, frame):
        raise KeyboardInterrupt('Stop requested; retain partial evidence')
    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, interrupt)
    try:
        for seed in PLAN['seeds']:
            for mode in PLAN['comparison_modes']:
                if not may_start_cohort(time.monotonic()-started):
                    status = 'time_reserve_stop_partial'
                    break
                label = f'{mode}-seed-{seed}'
                cmd = [sys.executable, str(BUNDLE/'path_evaluate.py'), '--execute', '--repo_root', str(root),
                       '--checkpoint', str(checkpoint), '--output', str(output/label), '--mode', mode,
                       '--seed', str(seed), '--wall_seconds', '120']
                print('PATH_CHILD_START', json.dumps({'mode': mode, 'seed': seed}), flush=True)
                with (output/(label+'.log')).open('x') as log:
                    child = subprocess.Popen(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    code = child.wait(timeout=125)
                assert code == 0, f'Child failure:{label},exit{code};no retry'
                s = json.loads((output/label/'summary.json').read_text())
                assert s['checkpoint_sha256'] == PLAN['checkpoint_sha256']
                assert s['first_episodes_finished'] == 100 and s['actor_unchanged'] and s['no_training_updates']
                assert s['command_input_audit']['steps_checked'] > 0 and s['control_audit']['resets_checked'] >= 100
                summaries.append(s)
                if mode == 'path':
                    import numpy as np
                    baseline = next(a for a in summaries if a['mode'] == 'heading' and a['seed'] == seed)
                    np.testing.assert_allclose(s['heading_reference_initial_rad'], baseline['heading_reference_initial_rad'], atol=1e-6)
                    np.testing.assert_allclose(s['position_origin_initial_xy'], baseline['position_origin_initial_xy'], atol=1e-5)
                print('PATH_COMPARISON_COMPLETE', json.dumps({'mode': mode, 'seed': seed}), flush=True)
            if status == 'time_reserve_stop_partial':
                break
        else:
            status = 'completed'
        assert digest(checkpoint) == PLAN['checkpoint_sha256']
    except BaseException as e:
        status, error_type = 'child_or_validation_failed_no_retry', type(e).__name__
        print('PATH_TRIAL_FAILURE', json.dumps({'error_type': error_type}), flush=True)
        raise
    finally:
        terminate_child()
        result = {'status': status, 'error_type': error_type, 'plan': PLAN, 'code_commit': commit,
                  'asset_commit': asset, 'worker_seconds': time.monotonic()-started,
                  'comparison_cohorts_completed': len(summaries), 'summaries': summaries,
                  'checkpoint_unchanged': digest(checkpoint) == PLAN['checkpoint_sha256'],
                  'no_training_updates': True, 'remote_persistence_verified': False}
        (output/'completion.json').write_text(json.dumps(result, indent=2))
        archive = output/'path-feedback-results.zip'
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(output.rglob('*')):
                if f.is_file() and f != archive:
                    assert f.suffix not in ['.pt', '.pkl']
                    z.write(f, str(f.relative_to(output)))
        from log_archive import emit_archive
        emit_archive(archive.read_bytes())
        print('PATH_TRIAL_FINISHED', json.dumps({k:v for k,v in result.items() if k not in ['summaries', 'plan']}), flush=True)
        timer.cancel()


if __name__ == '__main__':
    main()