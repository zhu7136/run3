"""Pure-Python promotion logic; testable without Isaac Sim or a GPU."""
from dataclasses import asdict, dataclass

SPEED_RANGES = ((0.3, 1.0), (0.8, 1.5), (1.3, 2.0), (1.8, 2.5), (2.3, 3.0))


@dataclass
class SpeedCurriculum:
    stage: int = 0
    episodes: int = 0
    successes: int = 0
    last_change_step: int = 0
    min_episodes: int = 4096
    min_stage_steps: int = 10000
    warmup_steps: int = 2000
    success_threshold: float = 0.85
    last_success_rate: float = 0.0

    @property
    def speed_range(self):
        return SPEED_RANGES[self.stage]

    def observe(self, step: int, completed: int, successful: int) -> bool:
        if not 0 <= successful <= completed:
            raise ValueError('successful must be in [0, completed]')
        if step - self.last_change_step < self.warmup_steps:
            return False
        self.episodes += completed
        self.successes += successful
        if self.episodes < self.min_episodes or step - self.last_change_step < self.min_stage_steps:
            return False
        self.last_success_rate = self.successes / self.episodes
        promote = self.last_success_rate >= self.success_threshold and self.stage < len(SPEED_RANGES) - 1
        self.episodes = self.successes = 0
        if promote:
            self.stage += 1
            self.last_change_step = step
        return promote

    def state_dict(self):
        return asdict(self)

    @classmethod
    def from_state_dict(cls, state):
        obj = cls(**state)
        if not 0 <= obj.stage < len(SPEED_RANGES):
            raise ValueError('invalid curriculum stage')
        return obj