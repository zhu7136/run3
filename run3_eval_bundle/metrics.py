"""CPU-testable first-episode metrics; no Isaac/torch/GPU imports."""
import numpy as np


def heading(quat_wxyz):
    q = np.asarray(quat_wxyz)
    w, x, y, z = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class FirstEpisodeMetrics:
    def __init__(self, positions, quaternions, joint_names, dt, horizon=20., exclude=2.):
        self.start = np.asarray(positions).copy()
        self.yaw0 = heading(quaternions)
        self.last_yaw = self.yaw0.copy()
        self.yaw_delta = np.zeros(len(self.start))
        self.max_heading = np.zeros(len(self.start))
        self.max_lateral = np.zeros(len(self.start))
        self.n = len(self.start)
        self.names = list(joint_names)
        self.dt, self.horizon, self.exclude = dt, horizon, exclude
        self.active = np.ones(self.n, dtype=bool)
        self.count = np.zeros(self.n, dtype=int)
        self.vx = np.zeros(self.n)
        self.mae = np.zeros(self.n)
        self.forward = np.zeros(self.n)
        self.contact = np.zeros((self.n, 2))
        self.torque_abs = np.zeros((self.n, len(joint_names)))
        self.demand_saturation = np.zeros_like(self.torque_abs)
        self.records = [None] * self.n

    def update(self, sample):
        """Must be called AFTER physics/termination compute, BEFORE automatic reset."""
        live = self.active.copy()
        elapsed = np.asarray(sample['elapsed'])
        yaw = heading(sample['quat'])
        delta = (yaw - self.last_yaw + np.pi) % (2 * np.pi) - np.pi
        self.yaw_delta[live] += delta[live]
        self.max_heading[live] = np.maximum(self.max_heading[live], np.abs(self.yaw_delta[live]))
        self.last_yaw[live] = yaw[live]
        measured = live & (elapsed >= self.exclude)
        self.count[measured] += 1
        vx = np.asarray(sample['velocity_body'])[:, 0]
        world = np.asarray(sample['velocity_world'])
        self.vx[measured] += vx[measured]
        self.mae[measured] += np.abs(vx[measured] - 3.)
        initial_forward = world[:, 0] * np.cos(self.yaw0) + world[:, 1] * np.sin(self.yaw0)
        self.forward[measured] += initial_forward[measured]
        self.contact[measured] += np.asarray(sample['foot_contact'])[measured]
        self.torque_abs[measured] += np.abs(sample['applied_torque_estimate'])[measured]
        limit = np.asarray(sample['effort_limit'])
        if np.any(limit <= 0):
            raise ValueError('Nonpositive effort limits cannot define saturation')
        self.demand_saturation[measured] += (np.abs(sample['computed_torque_estimate']) > .95 * limit)[measured]
        terminated = np.asarray(sample['terminated'], dtype=bool)
        timeout = np.asarray(sample['timeout'], dtype=bool)
        done = live & (terminated | timeout | (elapsed >= self.horizon - self.dt / 2))
        displacement = np.asarray(sample['position']) - self.start
        lateral = -displacement[:, 0] * np.sin(self.yaw0) + displacement[:, 1] * np.cos(self.yaw0)
        self.max_lateral[live] = np.maximum(self.max_lateral[live], np.abs(lateral[live]))
        for i in np.flatnonzero(done):
            count = int(self.count[i])
            survived = bool(elapsed[i] >= self.horizon - self.dt / 2 and not terminated[i])
            record = {
                'env_id': int(i), 'duration_seconds': float(elapsed[i]), 'survived_horizon': survived,
                'terminated': bool(terminated[i]), 'time_out': bool(timeout[i]),
                'poststartup_samples': count,
                'mean_vx_body_mps': float(self.vx[i] / count) if count else None,
                'mae_vx_body_mps': float(self.mae[i] / count) if count else None,
                'mean_velocity_initial_heading_mps': float(self.forward[i] / count) if count else None,
                'heading_change_deg': float(np.rad2deg(self.yaw_delta[i])),
                'max_abs_heading_change_deg': float(np.rad2deg(self.max_heading[i])),
                'max_abs_lateral_displacement_m': float(self.max_lateral[i]),
                'lateral_displacement_initial_heading_m': float(lateral[i]),
                'termination_terms': sample.get('termination_terms', {}).get(int(i), []),
                'left_right_contact_fraction': (self.contact[i] / count).tolist() if count else None,
                'left_right_contact_seconds_poststartup': (self.contact[i] * self.dt).tolist(),
                'mean_abs_applied_torque_estimate_Nm': (self.torque_abs[i] / count).tolist() if count else None,
                'computed_torque_gt_95pct_limit_fraction': (self.demand_saturation[i] / count).tolist() if count else None,
            }
            # Proposed engineering gate, not a prior project success criterion.
            record['proposed_straight_speed_gate_pass'] = bool(
                survived and count and record['mae_vx_body_mps'] <= .3
                and record['max_abs_heading_change_deg'] <= 10
                and record['max_abs_lateral_displacement_m'] <= .5)
            self.records[i] = record
        self.active[done] = False

    def summary(self):
        finished = [r for r in self.records if r is not None]
        survivors = [r for r in finished if r['survived_horizon']]
        return {
            'environments_requested': self.n, 'first_episodes_finished': len(finished),
            'incomplete_env_ids': np.flatnonzero(self.active).tolist(),
            'survived_horizon': len(survivors),
            'survival_fraction_of_requested': len(survivors) / self.n,
            'proposed_straight_speed_gate_passes': sum(r['proposed_straight_speed_gate_pass'] for r in finished),
            'mean_vx_body_survivors_only': float(np.mean([r['mean_vx_body_mps'] for r in survivors])) if survivors else None,
            'torque_semantics': 'IsaacLab implicit-actuator computed/applied estimates, not physical motor measurements',
            'episodes': finished,
        }