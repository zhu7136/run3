"""CPU-only tests for progression, reset ordering and isolated task setup."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

from run3_tools.curriculum import SPEED_RANGES, SpeedCurriculum

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'source/limx_rl_forge/limx_rl_forge/tasks/locomotion/robots/oli/run3/config.py'


class CurriculumTests(unittest.TestCase):
    def test_no_promotion_during_warmup(self):
        state = SpeedCurriculum(min_episodes=1, min_stage_steps=1)
        self.assertFalse(state.observe(100, 100, 100))
        self.assertEqual(state.episodes, 0)

    def test_failures_do_not_promote(self):
        state = SpeedCurriculum(min_episodes=100, min_stage_steps=10, warmup_steps=0)
        self.assertFalse(state.observe(100, 100, 84))
        self.assertEqual(state.stage, 0)

    def test_success_promotes_one_stage(self):
        state = SpeedCurriculum(min_episodes=100, min_stage_steps=10, warmup_steps=0)
        self.assertTrue(state.observe(100, 100, 85))
        self.assertEqual(state.speed_range, (0.8, 1.5))
        self.assertEqual(state.last_change_step, 100)

    def test_not_enough_samples(self):
        state = SpeedCurriculum()
        self.assertFalse(state.observe(10000, 4095, 4095))

    def test_speed_never_exceeds_three(self):
        state = SpeedCurriculum(min_episodes=1, min_stage_steps=1, warmup_steps=0)
        for step in range(1, 20):
            state.observe(step, 1, 1)
        self.assertEqual(state.stage, 4)
        self.assertEqual(state.speed_range[1], 3.0)
        self.assertEqual(len(SPEED_RANGES), 5)

    def test_state_roundtrip(self):
        state = SpeedCurriculum(stage=2, episodes=50, successes=48, last_change_step=10000)
        self.assertEqual(SpeedCurriculum.from_state_dict(state.state_dict()), state)

    def test_invalid_counts(self):
        with self.assertRaises(ValueError):
            SpeedCurriculum().observe(10000, 3, 4)

    @unittest.skipIf(torch is None, 'Optional tensor integration test requires PyTorch')
    def test_terminated_episode_cannot_promote(self):
        tree = ast.parse(CONFIG.read_text())
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'velocity_course')
        namespace = {'torch': torch, 'SpeedCurriculum': SpeedCurriculum}
        exec(compile(ast.Module(body=[func], type_ignores=[]), str(CONFIG), 'exec'), namespace)
        term = SimpleNamespace(cfg=SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=None)))
        state = SpeedCurriculum(min_episodes=1, min_stage_steps=1, warmup_steps=0)
        env = SimpleNamespace(
            device='cpu', common_step_counter=100,
            _run3_course=state, episode_length_buf=torch.tensor([2000]),
            max_episode_length=2000, max_episode_length_s=20,
            reward_manager=SimpleNamespace(_episode_sums={'track_lin_vel_xy_exp': torch.tensor([40.0])}),
            cfg=SimpleNamespace(rewards=SimpleNamespace(track_lin_vel_xy_exp=SimpleNamespace(weight=2.0))),
            termination_manager=SimpleNamespace(terminated=torch.tensor([True])),
            command_manager=SimpleNamespace(get_term=lambda _: term),
        )
        namespace['velocity_course'](env, [0])
        self.assertEqual(state.stage, 0)
        env.termination_manager.terminated[:] = False
        namespace['velocity_course'](env, [0])
        self.assertEqual(state.stage, 1)
        self.assertEqual(term.cfg.ranges.lin_vel_x, (0.8, 1.5))

    def test_upstream_task_registration_untouched(self):
        source = CONFIG.with_name('__init__.py').read_text()
        self.assertIn('LimX-Oli-31dof-Run3-Eval', source)
        self.assertNotIn('LimX-Oli-31dof-Velocity\'', source)


if __name__ == '__main__':
    unittest.main()