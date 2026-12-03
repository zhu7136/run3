"""Offline kinematic decomposition of EXISTING traces, not new simulation.

Using yaw-frame world velocity avoids treating body roll/pitch as yaw motion.
We report signed contributions separately; cancellation makes percentages invalid.
"""
import json
from pathlib import Path
import numpy as np

RESULTS = Path('/workspace/run3-isaaclab-eval-results')
OUT = Path(__file__).resolve().parent/'straight-preparation'
OUT.mkdir(exist_ok=True)
rows = []
for seed in (42,43,44):
    summaries = json.loads((RESULTS/f'seed-{seed}'/'summary.json').read_text())['episodes']
    with np.load(RESULTS/f'seed-{seed}'/'traces.npz',allow_pickle=False) as z:
        for env_id in range(8):
            r = summaries[env_id]
            if not r['survived_horizon']:
                continue
            mask = z['active_first_episode'][:,env_id]
            t = z['elapsed'][mask,env_id].astype(float)
            p = z['position'][mask,env_id].astype(float)
            w,x,y,v = z['quat'][mask,env_id].astype(float).T
            yaw = np.unwrap(np.arctan2(2*(w*v+x*y),1-2*(y*y+v*v)))
            vel = z['velocity_world'][mask,env_id].astype(float)
            forward = vel[:,0]*np.cos(yaw)+vel[:,1]*np.sin(yaw)
            side = -vel[:,0]*np.sin(yaw)+vel[:,1]*np.cos(yaw)
            relative_yaw = yaw-yaw[0]
            from_turning = forward*np.sin(relative_yaw)
            from_sideslip = side*np.cos(relative_yaw)
            projected = -vel[:,0]*np.sin(yaw[0])+vel[:,1]*np.cos(yaw[0])
            assert np.max(np.abs(projected-from_turning-from_sideslip))<1e-9
            # Traces are ~10Hz plus terminal points: integral is approximate.
            heading_lateral = float(np.trapezoid(from_turning,t))
            sideslip_lateral = float(np.trapezoid(from_sideslip,t))
            position_lateral = float(-(p[-1,0]-p[0,0])*np.sin(yaw[0])+(p[-1,1]-p[0,1])*np.cos(yaw[0]))
            rows.append({'seed':seed,'env_id':env_id,
                'final_lateral_from_forward_while_turned_m':heading_lateral,
                'final_lateral_from_yaw_frame_sideways_motion_m':sideslip_lateral,
                'final_lateral_from_positions_m':position_lateral,
                'integration_residual_m':position_lateral-heading_lateral-sideslip_lateral,
                'net_heading_change_deg':float(np.rad2deg(yaw[-1]-yaw[0])),
                'mean_signed_yaw_drift_radps':float((yaw[-1]-yaw[0])/(t[-1]-t[0])),
                'mean_abs_yaw_frame_sideways_speed_mps':float(np.trapezoid(np.abs(side),t)/(t[-1]-t[0]))})
def absolute_stats(key):
    a=np.abs([r[key] for r in rows])
    return {'mean':float(np.mean(a)),'median':float(np.median(a)),'max':float(np.max(a))}
result={'source':'existing evaluation TASK_20261203_771, first8 envs/seed, surviving first episodes ONLY',
    'not_a_new_experiment':True,'traced_survivors':len(rows),'full_survivor_cohort':278,
    'representativeness':'fixed first8 IDs per seed; descriptive subset, not all278 survivors',
    'mean_or_median_of_absolute_signed_contributions_NOT_percentages':{
        k:absolute_stats(k) for k in ['final_lateral_from_forward_while_turned_m',
        'final_lateral_from_yaw_frame_sideways_motion_m','integration_residual_m',
        'mean_signed_yaw_drift_radps','mean_abs_yaw_frame_sideways_speed_mps']},
    'rows':rows}
(OUT/'trace-diagnosis.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))