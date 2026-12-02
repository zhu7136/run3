"""Wall-time bounded runner with curriculum-aware checkpoints."""
import json
from pathlib import Path
import signal
import time

from rsl_rl.runners import OnPolicyRunner

from run3_tools.curriculum import SpeedCurriculum


class GracefulStop(Exception):
    pass


class BoundedRun3Runner(OnPolicyRunner):
    def __init__(self, *args, wall_time_seconds, **kwargs):
        if wall_time_seconds <= 0:
            raise ValueError('Run3 training requires a positive --wall_time_seconds')
        super().__init__(*args, **kwargs)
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
        }
        return super().save(path, metadata)

    def load(self, path, load_optimizer=True):
        infos = super().load(path, load_optimizer=load_optimizer)
        if not isinstance(infos, dict) or 'run3' not in infos:
            raise ValueError('Run3 resume requires a Run3 checkpoint with curriculum metadata')
        data = infos['run3']
        state = SpeedCurriculum.from_state_dict(data['curriculum'])
        # Physics environments restart; align stage-age with the new step clock.
        state.last_change_step -= data['env_step']
        self.env.unwrapped._run3_course = state
        self.env.unwrapped.command_manager.get_term('base_velocity').cfg.ranges.lin_vel_x = state.speed_range
        self.alg.entropy_coef = data['entropy_coef']
        self.tot_timesteps = data['tot_timesteps']
        self.tot_time = data['tot_time']
        # Base runner saves the zero-based index of the update just completed.
        self.current_learning_iteration += 1
        return infos

    def log(self, locs, *args, **kwargs):
        self.completed_updates += 1
        super().log(locs, *args, **kwargs)
        if self.stop_requested or time.monotonic() >= self.deadline:
            raise GracefulStop()

    def learn(self, *args, **kwargs):
        reason = 'iteration_limit'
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
            'curriculum': self.env.unwrapped._run3_course.state_dict(),
            'checkpoint': str(Path(self.log_dir) / 'model_final.pt'),
            'training_success_is_not_task_success': True,
        }
        Path(self.log_dir, 'run3_completion.json').write_text(json.dumps(summary, indent=2))
        print('RUN3_COMPLETION ' + json.dumps(summary), flush=True)