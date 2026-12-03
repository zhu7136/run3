"""Strict actor loading for a newly produced and independently hashed checkpoint."""
import hashlib
from pathlib import Path


def load_actor(path, expected_sha256, expected_iteration, device='cpu'):
    import torch
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('Checkpoint hash mismatch')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['iter'] != expected_iteration:
        raise ValueError('Checkpoint iteration mismatch')
    info = (state.get('infos') or {}).get('run3') or {}
    if not info.get('turn_recovery', {}).get('enabled'):
        raise ValueError('Expected a separately identified turn-recovery checkpoint')
    audit = info.get('command_input_audit') or {}
    if not (audit.get('steps_checked', 0) > 0 and audit.get('min_yaw_command_seen', 0) < -.25
            and audit.get('max_yaw_command_seen', 0) > .25):
        raise ValueError('Training policy command-input audit missing or insufficient')
    layers = []
    for i, (a, b) in enumerate(zip([510, 512, 256, 128], [512, 256, 128, 31])):
        layers.append(torch.nn.Linear(a, b))
        if i < 3:
            layers.append(torch.nn.ELU())
    actor = torch.nn.Sequential(*layers)
    actor.load_state_dict({k.removeprefix('actor.'): v for k, v in state['model_state_dict'].items() if k.startswith('actor.')}, strict=True)
    if not all(torch.isfinite(v).all() for v in actor.parameters()):
        raise ValueError('Nonfinite actor')
    actor.eval().to(device)
    for v in actor.parameters():
        v.requires_grad_(False)
    return actor