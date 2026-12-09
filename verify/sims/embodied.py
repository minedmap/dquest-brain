#!/usr/bin/env python
"""Open-loop body replay WITHOUT rendering, for behaviour readouts (runs in .venv-fly).

Same control loop as viz/embodied/replay_open_loop.py (decoder -> proboscis activation tau 30 ms -> position actuators;
DNp09/MDN/DNa -> CPG; aDN -> grooming), but no cameras/video: the logged joint angles ARE the behaviour (never pixels).

usage: .venv-fly/bin/python verify/sims/embodied.py jobs.json out.parquet
jobs.json: [{"parquet": path, "trial": k, "t_ms": 1300, "cond": name}, ...]
out: per (cond, trial) every 1 ms: t_ms, q_rostrum, q_haustellum, prob_act, prob_cmd, drive, turn, groom, x, y
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'viz' / 'embodied'))
from body import PROBOSCIS_EXTENDED, Decoder, GroomingProgram, descending_signal, pick_gl  # noqa: E402
from replay_open_loop import load_spikes, make_world_and_sim  # noqa: E402

LOG_EVERY_MS = 1.0


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    pick_gl()
    from flygym.compose import ActuatorType
    from flygym_demo.complex_terrain import CPGController, PreprogrammedSteps, make_tripod_cpg_network

    fly, leg_dofs, prob_dofs, sim, _ = make_world_and_sim((64, 64), food=None)
    dt_ms = sim.timestep * 1000.0
    dec = Decoder.from_table(); dec.dt_ms = dt_ms
    ext = np.array([PROBOSCIS_EXTENDED[d.name] for d in prob_dofs])
    jorder = [d.name for d in fly.get_jointdofs_order()]
    prob_q = [jorder.index(d.name) for d in prob_dofs]
    pre = PreprogrammedSteps()
    stand = pre.default_pose_by_dof_order(leg_dofs)
    log_every = int(round(LOG_EVERY_MS / dt_ms))
    rows = []
    t_all = time.time()
    cache = {}
    for jn, job in enumerate(jobs):
        t0 = time.time()
        n_steps = int(round(job['t_ms'] / dt_ms)) + 1
        if job.get('parquet'):
            spikes = load_spikes(Path(job['parquet']), int(job['trial']), dec.all_indices(), dt_ms, n_steps)
        else:
            spikes = [dict() for _ in range(n_steps)]
        dec.reset()
        cpg = make_tripod_cpg_network(timestep=sim.timestep, intrinsic_amplitude=0.0, seed=0)
        base_freq = cpg.intrinsic_freqs.copy()
        ctrl = CPGController(cpg_network=cpg, preprogrammed_steps=pre, output_dof_order=leg_dofs)
        groom = GroomingProgram(leg_dofs, stand)
        sim.reset()
        sim.set_actuator_inputs(fly.name, ActuatorType.POSITION, np.concatenate([stand, np.zeros(len(prob_dofs))]))
        sim.set_leg_adhesion_states(fly.name, np.ones(6, bool))
        sim.warmup()
        prob_act = 0.0
        for i in range(n_steps):
            dec.step(spikes[i])
            cmd = dec.commands()
            prob_act += (cmd['proboscis'] - prob_act) * dt_ms / 30.0
            sig = descending_signal(cmd)
            cpg.intrinsic_amps = np.repeat(np.abs(sig), 3)
            cpg.intrinsic_freqs = base_freq * np.repeat(np.where(sig >= 0, 1.0, -1.0), 3)
            act = ctrl.step()
            legs = groom.blend(act.joint_angles, cmd['groom'], i * sim.timestep)
            sim.set_actuator_inputs(fly.name, ActuatorType.POSITION, np.concatenate([legs, prob_act * ext]))
            sim.set_leg_adhesion_states(fly.name, groom.adhesion(act.adhesion_onoff, cmd['groom']))
            if i % log_every == 0:
                q = sim.get_joint_angles(fly.name)
                xy = sim.mj_data.qpos[:2]
                rows.append((job['cond'], int(job['trial']), round(i * dt_ms, 3), float(q[prob_q[0]]),
                             float(q[prob_q[1]]), prob_act, cmd['proboscis'], cmd['drive'], cmd['turn'], cmd['groom'],
                             float(xy[0]), float(xy[1])))
            sim.step()
        print(f'job {jn + 1}/{len(jobs)} {job["cond"]} trial {job["trial"]}: {time.time() - t0:.1f} s', flush=True)
    df = pd.DataFrame(rows, columns=['cond', 'trial', 't_ms', 'q_rostrum', 'q_haustellum', 'prob_act', 'prob_cmd',
                                     'drive', 'turn', 'groom', 'x', 'y'])
    df.to_parquet(out)
    print(f'wrote {out}: {len(jobs)} jobs in {time.time() - t_all:.0f} s', flush=True)


if __name__ == '__main__':
    main()
