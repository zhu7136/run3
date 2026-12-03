"""CPU config/entrypoint tests; do not instantiate Isaac Sim or train."""
import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

from run3_tools.straight_profiles import apply_straight_profile

ROOT = Path(__file__).resolve().parents[1]
TASK = 'LimX-Oli-31dof-Run3'


def config():
    return NS(
        commands=NS(base_velocity=NS(heading_command=False, rel_heading_envs=0.0,
                    ranges=NS(ang_vel_z=(0., 0.), lin_vel_y=(0., 0.), lin_vel_x=(2.3, 3.)))),
        rewards=NS(track_ang_vel_z_exp=NS(weight=2., params={'std': .5, 'command_name': 'base_velocity'}),
                   track_lin_vel_xy_exp=NS(weight=2., params={'std': .5})),
        observations=NS(policy='unchanged510', critic='unchanged'),
        physics=NS(dt=.002, decimation=5), actuators='original', terrain='original', events='original')


class StraightProfileTests(unittest.TestCase):
    def test_baseline_exact_noop(self):
        cfg = config(); before = copy.deepcopy(cfg)
        self.assertFalse(apply_straight_profile(cfg, 'baseline', TASK)['applied'])
        self.assertEqual(cfg, before)

    def test_only_one_field_changes(self):
        cfg = config(); expected = copy.deepcopy(cfg)
        expected.rewards.track_ang_vel_z_exp.params['std'] = .2
        report = apply_straight_profile(cfg, 'yaw_tight', TASK)
        self.assertEqual(cfg, expected)
        self.assertEqual(report['previous_value'], .5)

    def test_copy_on_write_prevents_shared_parameter_mutation(self):
        a = config(); b = config()
        a.rewards.track_ang_vel_z_exp.params = b.rewards.track_ang_vel_z_exp.params
        apply_straight_profile(a, 'yaw_tight', TASK)
        self.assertEqual(b.rewards.track_ang_vel_z_exp.params['std'], .5)

    def test_reapply_fails_instead_of_silent_override(self):
        cfg = config(); apply_straight_profile(cfg, 'yaw_tight', TASK)
        with self.assertRaises(ValueError): apply_straight_profile(cfg, 'yaw_tight', TASK)

    def test_other_tasks_rejected_before_mutation(self):
        cfg = config(); before = copy.deepcopy(cfg)
        for task in ['LimX-Oli-31dof-Run3-Eval', 'LimX-Oli-31dof-Velocity', None]:
            with self.assertRaises(ValueError): apply_straight_profile(cfg, 'yaw_tight', task)
        self.assertEqual(cfg, before)

    def test_heading_feedback_rejected(self):
        cfg = config(); cfg.commands.base_velocity.heading_command = True
        with self.assertRaises(ValueError): apply_straight_profile(cfg, 'yaw_tight', TASK)

    def test_nonzero_yaw_command_rejected(self):
        cfg = config(); cfg.commands.base_velocity.ranges.ang_vel_z = (-.1, .1)
        with self.assertRaises(ValueError): apply_straight_profile(cfg, 'yaw_tight', TASK)

    def test_nonzero_lateral_command_rejected(self):
        cfg = config(); cfg.commands.base_velocity.ranges.lin_vel_y = (-.1, .1)
        with self.assertRaises(ValueError): apply_straight_profile(cfg, 'yaw_tight', TASK)

    def test_unexpected_reward_baseline_rejected(self):
        for field,value in [('weight',3.),('std',.4),('command_name','other')]:
            cfg = config(); term = cfg.rewards.track_ang_vel_z_exp
            if field == 'weight': term.weight = value
            else: term.params[field] = value
            before = copy.deepcopy(cfg)
            with self.assertRaises(ValueError): apply_straight_profile(cfg, 'yaw_tight', TASK)
            self.assertEqual(cfg, before)

    def test_unknown_profile_rejected(self):
        with self.assertRaises(ValueError): apply_straight_profile(config(), 'typo', TASK)

    def test_reward_math_tightens_nonzero_error_without_changing_optimum(self):
        for std in [.5, .2]: self.assertEqual(math.exp(-0.0/std**2), 1.)
        for omega in [.02,.05,.1,.2,.5]:
            self.assertLess(math.exp(-omega**2/.2**2), math.exp(-omega**2/.5**2))

    def test_train_applies_profile_before_environment_creation(self):
        tree = ast.parse((ROOT/'scripts/rsl_rl/train.py').read_text())
        main = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        call = next(n for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                    and n.func.id=='apply_straight_profile')
        gym = next(n for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                   and isinstance(n.func.value,ast.Name) and n.func.value.id=='gym' and n.func.attr=='make')
        self.assertLess(call.lineno,gym.lineno)
        self.assertEqual([ast.unparse(n) for n in call.args],
                         ['env_cfg','args_cli.run3_straight_profile','args_cli.task'])

    def test_bootstrap_profile_is_cli_wired_and_recorded(self):
        text = (ROOT/'flux/bootstrap.py').read_text()
        self.assertIn("command += ['--run3_straight_profile', args.straight_profile]",text)
        self.assertIn("'straight_profile': args.straight_profile",text)
        self.assertIn("default='baseline'",text)
        runner = (ROOT/'run3_tools/runner.py').read_text()
        self.assertIn("'straight_profile': getattr(self.env.unwrapped, '_run3_straight_profile'", runner)

    def test_worker_watchdog_covers_setup_and_only_own_child(self):
        text = (ROOT/'flux/bootstrap.py').read_text()
        self.assertLess(text.index('watchdog.start()'), text.index('os.chdir(ROOT)'))
        self.assertIn('threading.Timer(args.hard_seconds, hard_stop)', text)
        self.assertIn('os.killpg(child.pid, signal.SIGKILL)', text)
        self.assertIn('os._exit(124)', text)
        self.assertIn('watchdog.cancel()', text)


if __name__=='__main__': unittest.main()