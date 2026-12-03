"""Frozen candidate cross-track reference, shared CPU/native-eval implementation."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PathControlConfig:
    heading_gain_per_s: float = 0.5
    yaw_rate_cap_rad_s: float = 0.2
    cross_track_gain_per_s: float = 0.5
    reference_offset_cap_rad: float = np.deg2rad(10.)
    reference_forward_speed_mps: float = 3.

    def __post_init__(self):
        for key, value in vars(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be positive and finite')
        if self.reference_offset_cap_rad >= np.pi/2:
            raise ValueError('Reference offset must remain below90degrees')


def path_rate_command(position_xy, origin_xy, yaw_now, initial_yaw,
                      config=PathControlConfig()):
    position, origin = np.asarray(position_xy, dtype=float), np.asarray(origin_xy, dtype=float)
    now, yaw0 = np.asarray(yaw_now, dtype=float), np.asarray(initial_yaw, dtype=float)
    if position.shape != origin.shape or position.shape != now.shape+(2,) or now.shape != yaw0.shape:
        raise ValueError('Position/origin require yaw-array shape plus a final XY dimension')
    if not all(np.isfinite(a).all() for a in [position, origin, now, yaw0]):
        raise ValueError('Finite position, origin and yaw values required')
    d = position-origin
    cross_track = -np.sin(yaw0)*d[..., 0]+np.cos(yaw0)*d[..., 1]
    offset = np.clip(-np.arctan2(config.cross_track_gain_per_s*cross_track,
                               config.reference_forward_speed_mps),
                     -config.reference_offset_cap_rad, config.reference_offset_cap_rad)
    error = (yaw0+offset-now+np.pi) % (2*np.pi)-np.pi
    command = np.clip(config.heading_gain_per_s*error,
                      -config.yaw_rate_cap_rad_s, config.yaw_rate_cap_rad_s)
    return command, {'cross_track_error_m': cross_track, 'reference_offset_rad': offset,
                     'heading_error_rad': error}