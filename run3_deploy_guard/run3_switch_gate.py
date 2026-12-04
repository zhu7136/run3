"""Simulation-only entry gate for the not-yet-validated run3 checkpoint.

This gate does NOT make the policy stand or run safely. It leaves the current
ability untouched and refuses GUI run3 takeover. No speed currently has a
validated on-ground handoff; do not invent a threshold that permits running.
"""
import math


def blocked_reason(axes):
    """Return why this GUI takeover is refused; no automatic enable path."""
    try:
        command = [float(axes[i]) for i in (1, 0, 3)]
    except (IndexError, TypeError, ValueError, OverflowError):
        return 'invalid_joystick_command'
    if not all(math.isfinite(v) for v in command):
        return 'nonfinite_joystick_command'
    if max(abs(v) for v in command) < 0.1:
        return 'zero_command_stand_takeover_not_validated'
    return 'on_ground_run3_takeover_not_validated'