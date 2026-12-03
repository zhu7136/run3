import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'run3_eval_bundle'))
from run3_tools.turn_recovery import apply_turn_recovery, install_command_audit
from turn_trial import PLAN
from turn_actor import load_actor


class TurnRecoveryTests(unittest.TestCase):
    def cfg(self):
        ranges = NS(ang_vel_z=(0., 0.), lin_vel_y=(0., 0.), lin_vel_x=(.3, 1.))
        cmd = NS(heading_command=False, rel_heading_envs=0., ranges=ranges, resampling_time_range=(10., 10.))
        reward = NS(weight=2., params={'std': .2})
        return NS(commands=NS(base_velocity=cmd), rewards=NS(track_ang_vel_z_exp=reward))

    def test_distribution_is_only_config_change(self):
        cfg = self.cfg()
        before = repr(cfg)
        result = apply_turn_recovery(cfg, True, 'LimX-Oli-31dof-Run3', 'yaw_tight')
        self.assertTrue(result['enabled'])
        self.assertEqual(cfg.commands.base_velocity.ranges.ang_vel_z, (-.3, .3))
        cfg.commands.base_velocity.ranges.ang_vel_z = (0., 0.)
        self.assertEqual(before, repr(cfg))

    def test_disabled_no_change(self):
        cfg = self.cfg()
        before = repr(cfg)
        self.assertFalse(apply_turn_recovery(cfg, False, 'other', 'baseline')['enabled'])
        self.assertEqual(before, repr(cfg))

    def test_wrong_task_rejected(self):
        with self.assertRaises(ValueError):
            apply_turn_recovery(self.cfg(), True, 'other', 'yaw_tight')

    def test_wrong_profile_rejected(self):
        with self.assertRaises(ValueError):
            apply_turn_recovery(self.cfg(), True, 'LimX-Oli-31dof-Run3', 'baseline')

    def test_existing_heading_feedback_rejected(self):
        cfg = self.cfg()
        cfg.commands.base_velocity.heading_command = True
        with self.assertRaises(ValueError):
            apply_turn_recovery(cfg, True, 'LimX-Oli-31dof-Run3', 'yaw_tight')

    def test_wrong_std_rejected(self):
        cfg = self.cfg()
        cfg.rewards.track_ang_vel_z_exp.params['std'] = .5
        with self.assertRaises(ValueError):
            apply_turn_recovery(cfg, True, 'LimX-Oli-31dof-Run3', 'yaw_tight')

    def environment(self, corrupt=False):
        command = torch.tensor([[3., 0., -.3], [3., 0., .3]])
        obs = torch.zeros(2, 510)
        obs[:, 6:9] = command
        if corrupt:
            obs[:, 8] = 0
        terms = ['base_ang_vel', 'projected_gravity', 'velocity_commands', 'joint_pos', 'joint_vel', 'actions']
        base = NS(num_envs=2, observation_manager=NS(active_terms={'policy': terms}),
                  command_manager=NS(get_command=lambda _: command))
        return NS(unwrapped=base, num_obs=102, num_obs_hist=5,
                  step=lambda actions: (obs, torch.zeros(2), torch.zeros(2), {}))

    def test_actual_command_audit(self):
        env = self.environment()
        state = install_command_audit(env)
        env.step(None)
        self.assertEqual(state['steps_checked'], 1)
        self.assertLess(state['min_yaw_command_seen'], -.25)
        self.assertGreater(state['max_yaw_command_seen'], .25)

    def test_missing_command_rejected(self):
        env = self.environment(corrupt=True)
        install_command_audit(env)
        with self.assertRaises(AssertionError):
            env.step(None)

    def test_wrong_order_rejected(self):
        env = self.environment()
        env.unwrapped.observation_manager.active_terms['policy'].reverse()
        with self.assertRaises(AssertionError):
            install_command_audit(env)

    def test_wrong_history_dimension_rejected(self):
        env = self.environment()
        env.num_obs_hist = 4
        with self.assertRaises(AssertionError):
            install_command_audit(env)

    def test_audit_preserves_returned_observation(self):
        env = self.environment()
        before = env.step(None)[0]
        install_command_audit(env)
        after = env.step(None)[0]
        self.assertIs(before, after)

    def test_budget_and_objective(self):
        self.assertEqual(PLAN['worker_hard_seconds'], 900)
        self.assertEqual(PLAN['automatic_retries'], 0)
        self.assertEqual(PLAN['max_training_updates'], 200)
        self.assertEqual(PLAN['training_num_envs'], 2048)
        self.assertEqual(PLAN['comparison_modes'], ['open', 'closed'])

    def test_loader_rejects_wrong_hash(self):
        with patch.object(Path, 'read_bytes', return_value=b'bytes'):
            with self.assertRaises(ValueError):
                load_actor('not-used.pt', 'wrong', 1)

    def test_loader_rejects_wrong_iteration(self):
        raw = b'bytes'
        with patch.object(Path, 'read_bytes', return_value=raw), patch('torch.load', return_value={'iter': 1}):
            with self.assertRaises(ValueError):
                load_actor('not-used.pt', hashlib.sha256(raw).hexdigest(), 2)

    def test_loader_rejects_missing_metadata(self):
        raw = b'bytes'
        with patch.object(Path, 'read_bytes', return_value=raw), patch('torch.load', return_value={'iter': 1, 'infos': {}}):
            with self.assertRaises(ValueError):
                load_actor('not-used.pt', hashlib.sha256(raw).hexdigest(), 1)

    def test_loader_rejects_missing_input_audit(self):
        raw = b'bytes'
        state = {'iter': 1, 'infos': {'run3': {'turn_recovery': {'enabled': True}}}}
        with patch.object(Path, 'read_bytes', return_value=raw), patch('torch.load', return_value=state):
            with self.assertRaises(ValueError):
                load_actor('not-used.pt', hashlib.sha256(raw).hexdigest(), 1)


if __name__ == '__main__':
    unittest.main()