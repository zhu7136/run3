"""Two trusted checkpoints, one private input file, bounded evaluation; never submits."""
import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import zipfile
from urllib.parse import urlsplit, parse_qs
import urllib.request

BUNDLE = Path(__file__).resolve().parent
MODELS = {
    'baseline': {'sha256': 'cddabe0c2a8a72b285075613ca82599d866fc3990995a6ff26e23bf90324c2db'},
    'yaw_tight': {'sha256': 'a693bcbdc3a8b461ed41db8fe4fa64582cc43aa0fdc890bc8f95d9810b92e93b'},
}
EVAL_SHA = 'aad12b6f991b474023699d3d6cfca19284ffabd45edaccbf7e3f24d3c2cf489c'
PLAN = {'models': MODELS, 'seeds': [42, 43, 44], 'environments_per_model_seed': 100,
        'first_episodes_per_model': 300, 'episode_seconds': 20, 'command': [3., 0., 0.],
        'worker_hard_seconds': 900, 'per_child_seconds': 120, 'child_exit_grace_seconds': 10,
        'archive_reserve_seconds': 90, 'automatic_retries': 0, 'training_updates': 0,
        'seed_matched_not_bitwise_identical_rollouts': True}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_actor(path, variant, device='cpu'):
    import torch
    if variant not in MODELS or digest(path) != MODELS[variant]['sha256']:
        raise ValueError('Untrusted variant/checkpoint pair')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['iter'] != 7789:
        raise ValueError('Wrong continuation iteration')
    layers = []
    for i, (a, b) in enumerate(zip([510, 512, 256, 128], [512, 256, 128, 31])):
        layers.append(torch.nn.Linear(a, b))
        if i < 3:
            layers.append(torch.nn.ELU())
    actor = torch.nn.Sequential(*layers)
    weights = {k.removeprefix('actor.'): v for k, v in state['model_state_dict'].items()
               if k.startswith('actor.')}
    actor.load_state_dict(weights, strict=True)
    if not all(torch.isfinite(p).all() for p in actor.parameters()):
        raise ValueError('Nonfinite actor')
    actor.eval().to(device)
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor


def make_input(baseline, candidate, output):
    import torch
    output = Path(output)
    if output.exists():
        raise FileExistsError('Refuse overwriting an input')
    payload = {'format': 'run3-paired-checkpoints-v1', 'models': {}}
    for variant, path in [('baseline', baseline), ('yaw_tight', candidate)]:
        verified_actor(path, variant)
        # Integer tensors avoid custom pickle classes or executable objects.
        data = Path(path).read_bytes()
        payload['models'][variant] = torch.frombuffer(bytearray(data), dtype=torch.uint8).clone()
    torch.save(payload, output)
    return {'file': output.name, 'sha256': digest(output), 'bytes': output.stat().st_size,
            'models': MODELS, 'private_delivery_required': True}


def unpack_input(path, expected_sha, destination):
    import torch
    if digest(path) != expected_sha:
        raise ValueError('Paired input hash mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != 'run3-paired-checkpoints-v1' or set(payload['models']) != set(MODELS):
        raise ValueError('Wrong paired input schema')
    data = {}
    for variant, tensor in payload['models'].items():
        if tensor.dtype != torch.uint8 or tensor.ndim != 1 or tensor.numel() > 10_000_000:
            raise ValueError('Invalid checkpoint byte tensor')
        data[variant] = tensor.numpy().tobytes()
        if hashlib.sha256(data[variant]).hexdigest() != MODELS[variant]['sha256']:
            raise ValueError('Contained checkpoint hash mismatch')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    paths = {}
    for variant, content in data.items():
        paths[variant] = destination / (variant + '.pt')
        paths[variant].write_bytes(content)
        verified_actor(paths[variant], variant)
    return paths


def child_main(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=tuple(MODELS), required=True)
    args, rest = p.parse_known_args(argv)
    if digest(BUNDLE / 'evaluate.py') != EVAL_SHA:
        raise ValueError('Frozen evaluator changed')
    import evaluate
    evaluate.SHA = MODELS[args.variant]['sha256']
    evaluate.load_actor = lambda path, device='cpu': verified_actor(path, args.variant, device)
    sys.argv = [str(BUNDLE / 'evaluate.py'), *rest]
    evaluate.main()


def stage_private_inputs(root, checkpoint_root, baseline_url, destination):
    """Use a Flux-mounted candidate plus a single-object Flux signed baseline URL."""
    mount = (Path(root) / checkpoint_root).resolve()
    if not mount.is_relative_to(Path(root).resolve()) or not mount.is_dir():
        raise ValueError('Expected candidate checkpoint mount missing')
    candidates = [p for p in mount.rglob('*.pt') if p.is_file()
                  and digest(p) == MODELS['yaw_tight']['sha256']]
    if len(candidates) != 1:
        raise ValueError('Expected one hash-matched candidate checkpoint')
    parsed = urlsplit(baseline_url)
    query = parse_qs(parsed.query)
    if (parsed.scheme != 'https' or parsed.hostname != 'limx-gradmotion.oss-cn-beijing.aliyuncs.com'
            or parsed.username is not None or parsed.password is not None
            or set(query) != {'OSSAccessKeyId', 'Expires', 'Signature'}
            or int(query.get('Expires', ['0'])[0]) < time.time() + 1000):
        raise ValueError('Require a sufficiently valid single-object Flux download grant')
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            raise RuntimeError('Checkpoint redirect refused')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    target = destination / 'baseline.pt'
    start = time.monotonic()
    try:
        opener = urllib.request.build_opener(NoRedirect())
        with opener.open(baseline_url, timeout=15) as response, target.open('xb') as stream:
            if response.status != 200:
                raise RuntimeError('Checkpoint HTTP status not 200')
            size = 0
            while True:
                if time.monotonic() - start > 40:
                    raise RuntimeError('Checkpoint download wall budget exhausted')
                block = response.read(65536)
                if not block:
                    break
                size += len(block)
                if size > 10_000_000:
                    raise RuntimeError('Checkpoint exceeds expected size bound')
                stream.write(block)
    except Exception as error:
        # Signed URLs are never printed, included in result files, or sent to children.
        raise RuntimeError('Private baseline download failed: ' + type(error).__name__) from None
    paths = {'baseline': target, 'yaw_tight': candidates[0]}
    for variant, path in paths.items():
        verified_actor(path, variant)
    print('PAIRED_PRIVATE_INPUTS_VERIFIED', json.dumps({
        'models': MODELS, 'account_credentials_supplied': False,
        'baseline_delivery': 'single-object signed Flux URL',
        'candidate_delivery': 'Flux checkpoint mount'}), flush=True)
    return paths


def run(args):
    print('PAIRED_EVAL_PLAN', json.dumps(PLAN), flush=True)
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
        print('PAIRED_EVAL_HARD_DEADLINE', flush=True)
        os._exit(124)
    timer = threading.Timer(900., hard_stop)
    timer.daemon = True
    timer.start()
    root = args.repo_root.resolve()
    code_commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                          text=True, timeout=10).strip()
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError('Use the previously verified IsaacLab Python3.10 image')
    manifest = json.loads((BUNDLE / 'manifest.json').read_text())
    for relative, expected in manifest['bundle_sha256'].items():
        if digest(BUNDLE / relative) != expected:
            raise ValueError('Frozen evaluator bundle changed: ' + relative)
    for relative, expected in manifest['training_source_sha256'].items():
        if digest(root / relative) != expected:
            raise ValueError('Training environment source changed: ' + relative)
    asset = subprocess.check_output(['git', '-C', str(root / 'humanoid-description'),
                                     'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    if asset != 'cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30':
        raise ValueError('Robot asset changed')
    if any(importlib.util.find_spec(x) is None for x in ['torch', 'numpy', 'isaaclab']):
        raise RuntimeError('Image missing dependencies; do not retry')
    output = args.output.resolve()
    if not output.is_relative_to(root):
        raise ValueError('Output must be within the checked-out repository')
    output.mkdir(parents=True, exist_ok=False)
    if args.baseline_url:
        if args.input is not None:
            raise ValueError('Choose exactly one input delivery mechanism')
        paths = stage_private_inputs(root, args.checkpoint_root, args.baseline_url, output / 'inputs')
    else:
        paths = unpack_input(args.input, args.input_sha256, output / 'inputs')
    summaries = []
    env = os.environ.copy()
    for key in ['flux', 'github', 'FLUX_API_KEY', 'GITHUB_TOKEN', 'GH_TOKEN',
                'WANDB_API_KEY', 'OPENAI_API_KEY']:
        env.pop(key, None)
    def interrupt(signum, frame):
        raise KeyboardInterrupt('Stop requested; retain partial evidence')
    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, interrupt)
    status = 'incomplete'
    try:
        for seed in PLAN['seeds']:
            for variant in MODELS:
                remaining = min(120., 900. - (time.monotonic() - started) - 100.)
                if remaining < 40:
                    raise RuntimeError('Time reserve exhausted; do not retry')
                target = output / f'{variant}-seed-{seed}'
                command = [sys.executable, str(Path(__file__).resolve()), 'child',
                           '--variant', variant, '--execute', '--repo_root', str(root),
                           '--checkpoint', str(paths[variant]), '--output', str(target),
                           '--seed', str(seed), '--num_envs', '100', '--wall_seconds', str(remaining)]
                print('PAIRED_CHILD_START', json.dumps({'variant': variant, 'seed': seed}), flush=True)
                with (output / f'{variant}-seed-{seed}.log').open('x') as log:
                    child = subprocess.Popen(command, cwd=root, env=env, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                    code = child.wait(timeout=remaining + 10.)
                if code:
                    raise RuntimeError(f'{variant}/{seed} failed; no retries')
                result = json.loads((target / 'summary.json').read_text())
                if (result['first_episodes_finished'] != 100 or not result['actor_unchanged']
                        or result['checkpoint_sha256'] != MODELS[variant]['sha256']):
                    raise ValueError('Incomplete or mismatched child result')
                result['variant'] = variant
                summaries.append(result)
                print('PAIRED_CHILD_COMPLETE', json.dumps({'variant': variant, 'seed': seed,
                        'first_episodes_finished': 100}), flush=True)
        for variant, path in paths.items():
            if digest(path) != MODELS[variant]['sha256']:
                raise ValueError('Evaluation modified an input checkpoint')
        status = 'completed'
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
        result = {'status': status, 'plan': PLAN, 'code_commit': code_commit,
                  'asset_commit': asset, 'cohorts_completed': len(summaries),
                  'summaries': summaries, 'no_training_updates': True,
                  'worker_seconds': time.monotonic() - started,
                  'remote_persistence_verified': False}
        (output / 'completion.json').write_text(json.dumps(result, indent=2))
        archive = output / 'paired-evaluation-results.zip'
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(output.rglob('*')):
                if path.is_file() and path != archive and not path.is_relative_to(output / 'inputs'):
                    z.write(path, str(path.relative_to(output)))
        from log_archive import emit_archive
        emit_archive(archive.read_bytes())
        print('PAIRED_EVAL_FINISHED', json.dumps({k: v for k, v in result.items()
                                              if k not in ['summaries', 'plan']}), flush=True)
        timer.cancel()


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'child':
        child_main(sys.argv[2:])
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument('--execute', action='store_true')
        parser.add_argument('--repo_root', type=Path, default=BUNDLE.parent)
        parser.add_argument('--input', type=Path)
        parser.add_argument('--input_sha256')
        parser.add_argument('--baseline_url', help='Private Flux grant; never commit this value')
        parser.add_argument('--checkpoint_root', default='resume_input')
        parser.add_argument('--output', type=Path, default=BUNDLE.parent / 'outputs/paired-eval')
        run(parser.parse_args())