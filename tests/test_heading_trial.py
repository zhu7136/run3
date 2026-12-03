"""CPU tests for heading math, simulator hook contracts and smoke gating."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'run3_eval_bundle'))
from heading_control import rate_command, probe_verdict
from heading_trial import PLAN


def extracted(name, context):
    tree = ast.parse((ROOT/'run3_eval_bundle/heading_evaluate.py').read_text())
    found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1
    module = ast.Module(body=found, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), '<actual-evaluator-hook>', 'exec'), context)
    return context[name]


class HeadingTrialTests(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(float(rate_command(1., 1.)), 0.)

    def test_signs(self):
        np.testing.assert_allclose(rate_command([.1, -.1], [0, 0]), [-.05, .05])

    def test_wrap(self):
        self.assertAlmostEqual(float(rate_command(np.deg2rad(179), np.deg2rad(-179))), np.deg2rad(1))

    def test_cap(self):
        np.testing.assert_allclose(rate_command([2, -2], [0, 0]), [-.2, .2])

    def test_rotation_invariance(self):
        self.assertAlmostEqual(float(rate_command(.3, .1)), float(rate_command(2.3, 2.1)))

    def test_shape(self):
        with self.assertRaises(ValueError):
            rate_command([0, 0], 0)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            rate_command(np.nan, 0)

    def test_bad_gain(self):
        with self.assertRaises(ValueError):
            rate_command(0, 0, kp=-1)

    def test_bad_cap(self):
        with self.assertRaises(ValueError):
            rate_command(0, 0, cap=0)

    def contexts(self, mode):
        command = torch.zeros(100, 3)
        command[:, 0] = 3
        manager = NS(get_command=lambda _: command)
        current = torch.linspace(-3.14, 3.14, 100)
        ctx = {'torch': torch, 'base': NS(device='cpu', command_manager=manager), 'args': NS(mode=mode),
               'reference': torch.zeros(100), 'current_yaw': lambda: current,
               'last_error': torch.zeros(100), 'command_calls': [0],
               'fixed_probe': torch.where(torch.arange(100) % 2 == 0, .2, -.2),
               'original_compute_command': lambda *a, **kw: command[:, 2].zero_()}
        return ctx, command

    def test_actual_closed_hook_matches_numpy(self):
        ctx, command = self.contexts('closed')
        extracted('command_after_compute', ctx)(dt=.01)
        np.testing.assert_allclose(command[:, 2].numpy(), rate_command(ctx['current_yaw']().numpy(), np.zeros(100)), atol=2e-7)
        self.assertEqual(ctx['command_calls'][0], 1)

    def test_actual_open_hook_preserves_zero(self):
        ctx, command = self.contexts('open')
        extracted('command_after_compute', ctx)(dt=.01)
        self.assertEqual(int(torch.count_nonzero(command[:, 2])), 0)

    def test_actual_probe_hook_signs(self):
        ctx, command = self.contexts('probe')
        extracted('command_after_compute', ctx)(dt=.01)
        torch.testing.assert_close(command[:, 2], ctx['fixed_probe'])

    def test_actual_hook_rejects_changed_linear_command(self):
        ctx, command = self.contexts('closed')
        command[0, 0] = 2.
        with self.assertRaises(AssertionError):
            extracted('command_after_compute', ctx)(dt=.01)

    def test_actual_hook_reapplied_after_resampling(self):
        ctx, command = self.contexts('closed')
        fn = extracted('command_after_compute', ctx)
        fn(dt=.01)
        first = command.clone()
        command[:, 2] = 0
        fn(dt=.01)
        torch.testing.assert_close(command, first)

    def test_actual_reset_updates_only_selected_references(self):
        current = torch.arange(100, dtype=torch.float32)*.01
        ctx = {'torch': torch, 'reference': torch.zeros(100), 'reset_count': [0],
               'original_reset': lambda ids: current.__setitem__(ids, -1.7), 'current_yaw': lambda: current}
        extracted('reset_and_reference', ctx)(torch.tensor([1, 9]))
        self.assertAlmostEqual(float(ctx['reference'][1]), -1.7, places=6)
        self.assertEqual(float(ctx['reference'][0]), 0.)
        self.assertEqual(ctx['reset_count'][0], 2)

    def test_actual_quaternion_yaw(self):
        angles = torch.tensor([-3.13, -.5, 0, .5, 3.13])
        q = torch.zeros(5, 4)
        q[:, 0], q[:, 3] = torch.cos(angles/2), torch.sin(angles/2)
        ctx = {'torch': torch, 'robot': NS(data=NS(root_quat_w=q))}
        torch.testing.assert_close(extracted('current_yaw', ctx)(), angles)

    def probe_data(self):
        episodes = [{'env_id': i, 'survived_horizon': True} for i in range(100)]
        rates = np.where(np.arange(100) % 2 == 0, .15, -.15)*200
        return episodes, rates, np.full(100, 200)

    def test_probe_pass(self):
        self.assertTrue(probe_verdict(*self.probe_data())['passed'])

    def test_probe_no_response_blocks(self):
        e, r, n = self.probe_data()
        self.assertFalse(probe_verdict(e, r*0, n)['passed'])

    def test_probe_wrong_direction_blocks(self):
        e, r, n = self.probe_data()
        self.assertFalse(probe_verdict(e, -r, n)['passed'])

    def test_probe_deaths_block(self):
        e, r, n = self.probe_data()
        for i in range(0, 12, 2):
            e[i]['survived_horizon'] = False
        self.assertFalse(probe_verdict(e, r, n)['passed'])

    def test_probe_incomplete_blocks(self):
        e, r, n = self.probe_data()
        self.assertFalse(probe_verdict(e[:-1], r, n)['passed'])

    def test_probe_no_samples_blocks(self):
        e, r, n = self.probe_data()
        self.assertFalse(probe_verdict(e, r, n*0)['passed'])

    def test_budget(self):
        self.assertEqual(PLAN['worker_hard_seconds'], 900)
        self.assertEqual(PLAN['automatic_retries'], 0)
        self.assertEqual(PLAN['training_updates'], 0)
        self.assertEqual(PLAN['seeds'], [42, 43, 44])


if __name__ == '__main__':
    unittest.main()