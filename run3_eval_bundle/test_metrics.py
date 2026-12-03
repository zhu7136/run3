import unittest
import numpy as np
from metrics import FirstEpisodeMetrics, heading


def quat(degrees):
    a = np.deg2rad(np.atleast_1d(degrees)) / 2
    return np.stack([np.cos(a), np.zeros_like(a), np.zeros_like(a), np.sin(a)], axis=1)


def sample(n=1, elapsed=20., yaw=0., vx=3., terminated=False, timeout=True):
    return {'position': np.tile([60., 0., .9], (n, 1)), 'quat': quat([yaw]*n),
        'velocity_body': np.tile([vx, 0., 0.], (n, 1)), 'velocity_world': np.tile([vx, 0., 0.], (n, 1)),
        'elapsed': np.full(n, elapsed), 'terminated': np.full(n, terminated), 'timeout': np.full(n, timeout),
        'foot_contact': np.tile([True, False], (n, 1)),
        'computed_torque_estimate': np.tile([11., 2.], (n, 1)),
        'applied_torque_estimate': np.tile([10., 2.], (n, 1)), 'effort_limit': np.full((n, 2), 10.)}


class MetricsTests(unittest.TestCase):
    def collector(self, yaw=0., n=1):
        return FirstEpisodeMetrics(np.tile([0., 0., .9], (n,1)), quat([yaw]*n), ['left', 'right'], .01)

    def test_straight_pass(self):
        c = self.collector()
        c.update(sample())
        r = c.records[0]
        self.assertTrue(r['proposed_straight_speed_gate_pass'])
        self.assertEqual(r['computed_torque_gt_95pct_limit_fraction'], [1., 0.])

    def test_early_fall_is_not_survival(self):
        c = self.collector()
        c.update(sample(elapsed=1., terminated=True, timeout=False))
        self.assertFalse(c.records[0]['survived_horizon'])
        self.assertIsNone(c.records[0]['mean_vx_body_mps'])

    def test_failed_episode_not_mixed_into_survivor_speed(self):
        c = self.collector(n=2)
        s = sample(n=2)
        s['terminated'][1] = True
        s['velocity_body'][1,0] = 99.
        c.update(s)
        self.assertEqual(c.summary()['mean_vx_body_survivors_only'], 3.)

    def test_reset_does_not_overwrite_first_episode(self):
        c = self.collector()
        c.update(sample(elapsed=5., terminated=True, timeout=False))
        original = c.records[0].copy()
        c.update(sample())
        self.assertEqual(c.records[0], original)

    def test_heading_wrap(self):
        c = self.collector(yaw=179.)
        c.update(sample(yaw=-179.))
        self.assertAlmostEqual(c.records[0]['heading_change_deg'], 2.)

    def test_initial_heading_lateral_not_world_y(self):
        c = self.collector(yaw=90.)
        s = sample(yaw=90.)
        s['position'][0] = [0., 60., .9]
        s['velocity_world'][0] = [0., 3., 0.]
        c.update(s)
        self.assertAlmostEqual(c.records[0]['lateral_displacement_initial_heading_m'], 0.)
        self.assertAlmostEqual(c.records[0]['mean_velocity_initial_heading_mps'], 3.)

    def test_timeout_plus_termination_is_failure(self):
        c = self.collector()
        c.update(sample(terminated=True, timeout=True))
        self.assertFalse(c.records[0]['survived_horizon'])

    def test_curving_fails_straight_gate(self):
        c = self.collector()
        c.update(sample(yaw=115.))
        self.assertFalse(c.records[0]['proposed_straight_speed_gate_pass'])

    def test_incomplete_cohort_visible(self):
        c = self.collector()
        self.assertEqual(c.summary()['incomplete_env_ids'], [0])
        self.assertEqual(c.summary()['first_episodes_finished'], 0)

    def test_nonpositive_limits_rejected(self):
        c = self.collector()
        s = sample()
        s['effort_limit'][0,0] = 0.
        with self.assertRaises(ValueError):
            c.update(s)

    def test_startup_excluded(self):
        c = self.collector()
        c.update(sample(elapsed=1., vx=0., timeout=False))
        c.update(sample())
        self.assertEqual(c.records[0]['mean_vx_body_mps'], 3.)

    def test_temporary_turn_not_hidden_by_final_heading(self):
        c = self.collector()
        c.update(sample(elapsed=5., yaw=90., timeout=False))
        c.update(sample(yaw=0.))
        self.assertAlmostEqual(c.records[0]['heading_change_deg'], 0.)
        self.assertAlmostEqual(c.records[0]['max_abs_heading_change_deg'], 90.)
        self.assertFalse(c.records[0]['proposed_straight_speed_gate_pass'])


if __name__ == '__main__':
    unittest.main()