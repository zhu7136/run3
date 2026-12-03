"""Bounded heading-reference command; no simulator or GPU imports."""
import numpy as np


def rate_command(yaw_now, yaw_reference, kp=0.5, cap=0.2):
    now, reference = np.asarray(yaw_now, dtype=float), np.asarray(yaw_reference, dtype=float)
    if now.shape != reference.shape or not np.isfinite(now).all() or not np.isfinite(reference).all():
        raise ValueError('Finite, identically shaped yaw arrays required')
    if not np.isfinite(kp) or not np.isfinite(cap) or kp <= 0 or cap <= 0:
        raise ValueError('Positive finite kp and cap required')
    return np.clip(kp * ((reference - now + np.pi) % (2*np.pi) - np.pi), -cap, cap)


def probe_verdict(episodes, rates, counts):
    """Predeclared smoke gate, NOT a straight-running success criterion.

    Independent randomized envs receive alternating +0.2/-0.2 rad/s commands.
    Require >=90% survival separately, >=45 measured envs/group, and consistent
    signed response during seconds2--4. Failure blocks all closed-loop cohorts.
    """
    groups = {}
    for sign, parity in [('positive', 0), ('negative', 1)]:
        group = [e for e in episodes if e['env_id'] % 2 == parity]
        usable = [e['env_id'] for e in group if e['survived_horizon'] and counts[e['env_id']] > 0]
        groups[sign] = {'requested': 50, 'survived': sum(e['survived_horizon'] for e in group),
                        'measured_survivors': len(usable),
                        'mean_yaw_rate_rad_s': float(np.mean([rates[i]/counts[i] for i in usable])) if usable else None}
    valid = (len(episodes) == 100 and all(g['survived'] >= 45 and g['measured_survivors'] >= 45 for g in groups.values()))
    if valid:
        pos, neg = groups['positive']['mean_yaw_rate_rad_s'], groups['negative']['mean_yaw_rate_rad_s']
        valid = bool(pos > .025 and neg < -.025 and pos-neg > .08)
    return {'passed': valid, 'groups': groups,
            'thresholds': {'min_surviving_measured_per50': 45, 'positive_rate_gt_rad_s': .025,
                           'negative_rate_lt_rad_s': -.025, 'rate_difference_gt_rad_s': .08},
            'meaning': 'Small-command plumbing/response smoke gate only; not independent training replication or deployment validation'}