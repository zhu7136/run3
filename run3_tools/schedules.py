"""Explicit absolute-update entropy schedule independent of image RSL fork."""


def entropy_at_update(completed_updates, initial=0.01, rate=0.8, interval=500, minimum=0.001):
    if completed_updates < 0 or interval <= 0 or initial <= 0 or not 0 < rate <= 1 or minimum < 0:
        raise ValueError('Invalid entropy schedule')
    return max(minimum, initial * rate ** (completed_updates // interval))


def assert_state_equal(actual, expected, torch):
    """Compare loaded model/optimizer tensors exactly, ignoring device placement."""
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or not torch.equal(actual.detach().cpu(), expected.detach().cpu()):
            raise RuntimeError('Native checkpoint restoration tensor mismatch')
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise RuntimeError('Native checkpoint restoration keys mismatch')
        for key in expected:
            assert_state_equal(actual[key], expected[key], torch)
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise RuntimeError('Native checkpoint restoration sequence mismatch')
        for left, right in zip(actual, expected):
            assert_state_equal(left, right, torch)
    elif actual != expected:
        raise RuntimeError('Native checkpoint restoration value mismatch')