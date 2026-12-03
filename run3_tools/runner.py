"""Wall-time bounded runner with curriculum-aware checkpoints."""
import json
from pathlib import Path
import signal
import time

from rsl_rl.runners import OnPolicyRunner

from run3_tools.curriculum import SpeedCurriculum
from run3_tools.schedules import entropy_at_update, assert_state_equal


class GracefulStop(Exception):
    pass


class BoundedRun3Runner(OnPolicyRunner):
    def __init__(self, *args, wall_time_seconds, explicit_entropy_decay=False, **kwargs):
        if wall_time_seconds <= 0:
            raise ValueError('Run3 training requires a positive --wall_time_seconds')
        super().__init__(*args, **kwargs)
        self.wall_time_seconds = wall_time_seconds
        self.explicit_entropy_decay = explicit_entropy_decay
        self.entropy_schedule = {
            'initial': self.cfg['algorithm']['entropy_coef'],
            'rate': self.cfg.get('entropy_decay_rate', 0.8),
            'interval': self.cfg.get('entropy_decay_interval', 500),
            'minimum': self.cfg.get('entropy_decay_min', 0.001),
        }
        if explicit_entropy_decay:
            # Ensure the same schedule cannot also run inside a different base fork.
            self.cfg['entropy_decay'] = False
        self.deadline = time.monotonic() + wall_time_seconds
        self.stop_requested = False
        self.completed_updates = 0
        self._old_handlers = {}
        for sig in (signal.SIGTERM, signal.SIGINT):
            self._old_handlers[sig] = signal.signal(sig, self._request_stop)

    def _request_stop(self, signum, frame):
        self.stop_requested = True

    def save(self, path, infos=None):
        metadata = dict(infos or {})
        state = getattr(self.env.unwrapped, '_run3_course', SpeedCurriculum())
        metadata['run3'] = {
            'curriculum': state.state_dict(),
            'env_step': int(self.env.unwrapped.common_step_counter),
            'completed_updates_this_invocation': self.completed_updates,
            'entropy_coef': self.alg.entropy_coef,
            'tot_timesteps': self.tot_timesteps,
            'tot_time': self.tot_time,
            'global_completed_updates': int(self.current_learning_iteration) + 1,
            'explicit_entropy_schedule': self.entropy_schedule if self.explicit_entropy_decay else None,
            'straight_profile': getattr(self.env.unwrapped, '_run3_straight_profile', {'profile': 'baseline', 'applied': False}),
            'turn_recovery': getattr(self.env.unwrapped, '_run3_turn_recovery', {'enabled': False}),
            'command_input_audit': getattr(self.env.unwrapped, '_run3_command_input_audit', None),
        }
        return super().save(path, metadata)

    def load(self, path, load_optimizer=True):
        import torch
        expected = torch.load(path, map_location='cpu', weights_only=True)
        infos = super().load(path, load_optimizer=load_optimizer)
        if not isinstance(infos, dict) or 'run3' not in infos:
            raise ValueError('Run3 resume requires a Run3 checkpoint with curriculum metadata')
        data = infos['run3']
        policy = getattr(self.alg, 'policy', None)
        if policy is None:
            policy = self.alg.actor_critic
        assert_state_equal(policy.state_dict(), expected['model_state_dict'], torch)
        if load_optimizer:
            assert_state_equal(self.alg.optimizer.state_dict(), expected['optimizer_state_dict'], torch)
        state = SpeedCurriculum.from_state_dict(data['curriculum'])
        # Physics environments restart; align stage-age with the new step clock.
        state.last_change_step -= data['env_step']
        self.env.unwrapped._run3_course = state
        self.env.unwrapped.command_manager.get_term('base_velocity').cfg.ranges.lin_vel_x = state.speed_range
        self.alg.entropy_coef = data['entropy_coef']
        self.tot_timesteps = data['tot_timesteps']
        self.tot_time = data['tot_time']
        # Base runner saves the zero-based index of the update just completed.
        self.current_learning_iteration = int(expected['iter']) + 1
        if self.explicit_entropy_decay:
            self.alg.entropy_coef = entropy_at_update(self.current_learning_iteration, **self.entropy_schedule)
        print('RUN3_NATIVE_RESUME_VERIFIED ' + json.dumps({
            'model_exact': True, 'optimizer_exact': bool(load_optimizer),
            'next_global_iteration': self.current_learning_iteration,
            'restored_total_timesteps': self.tot_timesteps,
            'curriculum': state.state_dict(), 'entropy_coef_next_update': self.alg.entropy_coef,
            'simulator_and_rng_restored': False,
        }), flush=True)
        return infos

    def log(self, locs, *args, **kwargs):
        self.completed_updates += 1
        self.current_learning_iteration = int(locs['it'])
        if self.explicit_entropy_decay:
            self.alg.entropy_coef = entropy_at_update(self.current_learning_iteration + 1, **self.entropy_schedule)
        super().log(locs, *args, **kwargs)
        if self.explicit_entropy_decay and self.writer is not None:
            self.writer.add_scalar('Run3/entropy_coef_next_update', self.alg.entropy_coef, self.current_learning_iteration)
        if self.stop_requested or time.monotonic() >= self.deadline:
            raise GracefulStop()

    def learn(self, *args, **kwargs):
        reason = 'iteration_limit'
        self.deadline = time.monotonic() + self.wall_time_seconds
        try:
            super().learn(*args, **kwargs)
        except GracefulStop:
            reason = 'signal' if self.stop_requested else 'soft_time_limit'
        finally:
            # Saving here is safe only after a completed update or normal exit.
            # An exception during optimizer/rollout is not a successful run.
            for sig, handler in self._old_handlers.items():
                signal.signal(sig, handler)
        self.save(str(Path(self.log_dir) / 'model_final.pt'))
        summary = {
            'stop_reason': reason,
            'completed_updates': self.completed_updates,
            'global_completed_updates': int(self.current_learning_iteration) + 1,
            'entropy_coef': self.alg.entropy_coef,
            'curriculum': self.env.unwrapped._run3_course.state_dict(),
            'checkpoint': str(Path(self.log_dir) / 'model_final.pt'),
            'training_success_is_not_task_success': True,
            'command_input_audit': getattr(self.env.unwrapped, '_run3_command_input_audit', None),
            'turn_recovery': getattr(self.env.unwrapped, '_run3_turn_recovery', {'enabled': False}),
        }
        Path(self.log_dir, 'run3_completion.json').write_text(json.dumps(summary, indent=2))
        print('RUN3_COMPLETION ' + json.dumps(summary), flush=True)