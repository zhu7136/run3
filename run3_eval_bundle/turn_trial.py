"""One900s GPU experiment: audit original probe,200-update recovery, conditional eval."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile

BUNDLE = Path(__file__).resolve().parent
INPUT_SHA = 'a693bcbdc3a8b461ed41db8fe4fa64582cc43aa0fdc890bc8f95d9810b92e93b'
PLAN = {'worker_hard_seconds': 900, 'max_training_updates': 200, 'training_soft_seconds': 360,
        'training_process_max_seconds': 480, 'training_num_envs': 2048, 'seed': 42,
        'one_changed_training_field': 'commands.base_velocity.ranges.ang_vel_z',
        'old_yaw_range_rad_s': [0., 0.], 'new_yaw_range_rad_s': [-.3, .3],
        'input_checkpoint_sha256': INPUT_SHA, 'optimizer_resume': True,
        'reward_profile': 'yaw_tight', 'network_dimensions_unchanged': True,
        'automatic_retries': 0, 'smoke_seconds': 4, 'smoke_envs': 100,
        'comparison_seeds': [42, 43, 44], 'comparison_modes': ['open', 'closed'],
        'comparison_envs_each': 100, 'comparison_horizon_seconds': 20,
        'heading_gain_per_s': .5, 'yaw_command_cap_rad_s': .2,
        'archive_reserve_seconds': 90, 'protocol': 'turn-recovery-v1',
        'failure_rule': 'Stop on audit/child failure; after training stop if signed response smoke fails; never retry'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--execute', action='store_true')
    p.add_argument('--repo_root', type=Path, default=BUNDLE.parent)
    p.add_argument('--checkpoint_root', default='resume_input')
    args = p.parse_args()
    print('TURN_TRIAL_PLAN', json.dumps(PLAN), flush=True)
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
        print('TURN_TRIAL_HARD_DEADLINE', flush=True)
        os._exit(124)
    timer = threading.Timer(900., hard_stop)
    timer.daemon = True
    timer.start()
    root = args.repo_root.resolve()
    assert sys.version_info[:2] == (3, 10)
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    asset = subprocess.check_output(['git', '-C', str(root/'humanoid-description'), 'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    assert asset == 'cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30'
    for f, expected in json.loads((BUNDLE/'turn_manifest.json').read_text()).items():
        assert digest(root/f) == expected, f
    frozen = json.loads((BUNDLE/'manifest.json').read_text())
    for group, prefix in [('bundle_sha256', BUNDLE), ('training_source_sha256', root)]:
        for f, expected in frozen[group].items():
            assert digest(prefix/f) == expected, f
    mount = (root/args.checkpoint_root).resolve()
    assert mount.is_relative_to(root) and mount.is_dir()
    matches = [f for f in mount.rglob('*.pt') if f.is_file() and digest(f) == INPUT_SHA]
    assert len(matches) == 1
    original = matches[0]
    from paired import verified_actor
    verified_actor(original, 'yaw_tight')
    output = root/'outputs/turn-recovery'
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ['flux', 'github', 'FLUX_API_KEY', 'GH_TOKEN', 'GITHUB_TOKEN', 'WANDB_API_KEY', 'OPENAI_API_KEY']:
        env.pop(key, None)
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    status, preprobe, postprobe, training, summaries = 'incomplete', None, None, None, []
    def run_child(cmd, logname, limit):
        nonlocal child
        print('TURN_CHILD_START', json.dumps({'log': logname, 'wall_limit_seconds': limit}), flush=True)
        with (output/logname).open('x') as log:
            child = subprocess.Popen(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            code = child.wait(timeout=limit)
        if code:
            raise RuntimeError(f'Child failed:{logname},exit{code};no retry')
    def evaluate(label, mode, seed, checkpoint, sha=None, iteration=None):
        remaining = min(120., 900.-(time.monotonic()-started)-100.)
        if remaining < 45:
            raise TimeoutError('Preserve archive reserve; no more cohorts')
        target = output/label
        cmd = [sys.executable, str(BUNDLE/'heading_evaluate.py'), '--execute', '--repo_root', str(root),
               '--checkpoint', str(checkpoint), '--output', str(target), '--mode', mode, '--seed', str(seed),
               '--wall_seconds', str(remaining), '--compact_traces']
        if sha:
            cmd += ['--turn_checkpoint_sha256', sha, '--turn_checkpoint_iteration', str(iteration)]
        run_child(cmd, label+'.log', remaining+10.)
        result = json.loads((target/'summary.json').read_text())
        assert result['first_episodes_finished'] == 100 and result['actor_unchanged'] and result['no_training_updates']
        assert result['command_input_audit']['steps_checked'] > 0
        assert result['checkpoint_sha256'] == (sha or INPUT_SHA)
        return result
    def interrupt(signum, frame):
        raise KeyboardInterrupt('Stop requested; retain partial evidence')
    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, interrupt)
    try:
        preprobe = evaluate('before-probe', 'probe', 42, original)
        print('TURN_BEFORE_RESPONSE', json.dumps(preprobe['response_smoke']), flush=True)
        # This experiment specifically tests recovery from the observed signed-command failure.
        if preprobe['response_smoke']['passed']:
            status = 'unexpected_original_response_pass_stop_for_diagnosis'
        else:
            assert 900.-(time.monotonic()-started) > 580
            command = [sys.executable, 'scripts/rsl_rl/train.py', '--headless', '--task', 'LimX-Oli-31dof-Run3',
                       '--seed', '42', '--num_envs', '2048', '--max_iterations', '200', '--wall_time_seconds', '360',
                       '--save_interval', '100', '--logger', 'tensorboard', '--note', 'run3_turn_recovery',
                       '--run3_resume_file', str(original), '--run3_resume_sha256', INPUT_SHA,
                       '--run3_explicit_entropy_decay', '--run3_straight_profile', 'yaw_tight', '--run3_turn_recovery']
            run_child(command, 'training.log', min(480., 900.-(time.monotonic()-started)-100.))
            manifests = list((root/'logs/rsl_rl/run3_turn_recovery').glob('*/run3_completion.json'))
            assert len(manifests) == 1
            completion = json.loads(manifests[0].read_text())
            assert 0 < completion['completed_updates'] <= 200 and completion['turn_recovery']['enabled']
            checkpoint = Path(completion['checkpoint']).resolve()
            assert checkpoint.is_relative_to(root) and checkpoint.is_file()
            import torch
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            iteration, sha = state['iter'], digest(checkpoint)
            assert iteration == 7789+completion['completed_updates'] and state['optimizer_state_dict']
            from turn_actor import load_actor
            load_actor(checkpoint, sha, iteration)
            assert digest(original) == INPUT_SHA
            training = {'completion': completion, 'checkpoint_sha256': sha, 'checkpoint_iteration': iteration,
                        'checkpoint_bytes': checkpoint.stat().st_size, 'source_checkpoint_unchanged': True,
                        'checkpoint_remote_persistence_verified': False}
            (output/'training_manifest.json').write_text(json.dumps(training, indent=2))
            for f in ['env.yaml', 'agent.yaml']:
                source = manifests[0].parent/'params'/f
                assert source.is_file()
                shutil.copyfile(source, output/('training-'+f))
            print('TURN_TRAINING_COMPLETE', json.dumps(training), flush=True)
            postprobe = evaluate('after-probe', 'probe', 42, checkpoint, sha, iteration)
            print('TURN_AFTER_RESPONSE', json.dumps(postprobe['response_smoke']), flush=True)
            if not postprobe['response_smoke']['passed']:
                status = 'recovery_response_smoke_failed_comparison_not_run'
            else:
                for seed in [42, 43, 44]:
                    for mode in ['open', 'closed']:
                        result = evaluate(f'{mode}-seed-{seed}', mode, seed, checkpoint, sha, iteration)
                        summaries.append(result)
                        print('TURN_COMPARISON_COMPLETE', json.dumps({'mode': mode, 'seed': seed}), flush=True)
                status = 'completed'
    except TimeoutError:
        status = 'time_reserve_stop'
        raise
    except Exception:
        status = 'child_or_validation_failed_no_retry'
        raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
        result = {'status': status, 'plan': PLAN, 'code_commit': commit, 'asset_commit': asset,
                  'worker_seconds': time.monotonic()-started, 'before_probe': preprobe, 'after_probe': postprobe,
                  'training': training, 'comparison_cohorts_completed': len(summaries), 'summaries': summaries,
                  'remote_persistence_verified': False}
        (output/'completion.json').write_text(json.dumps(result, indent=2))
        archive = output/'turn-recovery-results.zip'
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(output.rglob('*')):
                if f.is_file() and f != archive:
                    assert f.suffix not in ['.pt', '.pkl'], 'Never emit weights or pickled configs'
                    z.write(f, str(f.relative_to(output)))
        from log_archive import emit_archive
        emit_archive(archive.read_bytes())
        print('TURN_TRIAL_FINISHED', json.dumps({k: v for k, v in result.items()
                                                if k not in ['before_probe', 'after_probe', 'summaries', 'training', 'plan']}), flush=True)
        timer.cancel()


if __name__ == '__main__':
    main()