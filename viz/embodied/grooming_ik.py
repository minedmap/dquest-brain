#!/usr/bin/env python
"""Derive the foreleg antennal-grooming poses used by the decoder by inverse kinematics on the NeuroMechFly body.

The brain-only model has no VNC, so grooming is a SCRIPTED MOTOR PROGRAM gated by the brain's aDN1/aDN2 activity
(simplified approximation). Rather than hand-picking angles, this solves for the 7 active DoFs of each foreleg so that
the leg's tarsus wraps the same-side antenna: the tibia-tarsus joint just above/in front of the antenna and the
tarsus tip below/behind it, for a dorsal ("up") and a ventral ("down") phase of the sweep. The decoder oscillates
between the two. Output: viz/embodied/grooming_poses.json (rad, by DoF name). Run with .venv-fly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from body import build_fly  # noqa: E402


def main():
    import mujoco as mj
    from scipy.optimize import minimize
    from flygym.compose import FlatGroundWorld
    from flygym.utils.math import Rotation3D
    from flygym_demo.complex_terrain import PreprogrammedSteps

    fly, leg_dofs, _ = build_fly()
    w = FlatGroundWorld()
    w.add_fly(fly, [0, 0, 0.5], Rotation3D('quat', [1, 0, 0, 0]))
    m, d = w.compile()
    jname = {m.joint(i).name.split('/')[-1]: i for i in range(m.njnt)}
    bname = {m.body(i).name.split('/')[-1]: i for i in range(m.nbody)}
    gname = {m.geom(i).name.split('/')[-1]: i for i in range(m.ngeom)}
    stand = dict(zip([x.name for x in leg_dofs], PreprogrammedSteps().default_pose_by_dof_order(leg_dofs)))
    for n, v in stand.items():
        d.qpos[m.jnt_qposadr[jname[n]]] = v
    mj.mj_kinematics(m, d)

    def pos(n):  # bodies without DoFs (head, antennae) are fused at compile time: use their geoms then
        return d.xpos[bname[n]] if n in bname else d.geom_xpos[gname[n]]

    def rel(n):  # relative to the thorax; the fly is spawned axis-aligned, so world axes = thorax axes
        return pos(n) - pos('c_thorax')

    poses = {}
    for side, sgn in (('l', 1.0), ('r', -1.0)):
        leg = f'{side}f'
        dofs = [x.name for x in leg_dofs if x.child.pos == leg]
        adr = [m.jnt_qposadr[jname[n]] for n in dofs]
        ant = rel(f'{side}_funiculus')
        x0 = np.array([stand[n] for n in dofs])
        for phase, dz in (('up', 0.10), ('down', -0.12)):
            # joint of tibia/tarsus in front of and above/below the antenna; tarsus tip hooked behind it
            t_joint = ant + np.array([0.10, 0.04 * sgn, dz + 0.06])
            t_tip = ant + np.array([-0.05, -0.02 * sgn, dz - 0.20])

            def cost(x):
                d.qpos[adr] = x
                mj.mj_kinematics(m, d)
                c = np.sum((rel(f'{leg}_tarsus1') - t_joint) ** 2) + 0.5 * np.sum((rel(f'{leg}_tarsus5') - t_tip) ** 2)
                # keep the tibia clear of the eye/head centre and stay near the standing pose
                c += 0.5 * max(0.0, 0.35 - np.linalg.norm(rel(f'{leg}_tibia') - rel('c_head'))) ** 2
                return c + 1e-3 * np.sum((x - x0) ** 2)

            best = None
            for k in range(12):  # multi-start
                start = x0 + np.random.default_rng(k).normal(0, 0.8, len(x0))
                r = minimize(cost, start, method='L-BFGS-B', bounds=[(v - 2.6, v + 2.6) for v in x0])
                if best is None or r.fun < best.fun:
                    best = r
            d.qpos[adr] = best.x
            mj.mj_kinematics(m, d)
            err = np.linalg.norm(rel(f'{leg}_tarsus1') - t_joint)
            poses.setdefault(phase, {}).update({n: float(v) for n, v in zip(dofs, best.x)})
            print(f'{leg} {phase}: residual {best.fun:.4f}, tibia-tarsus joint {err * 1000:.0f} µm from target, '
                  f'antenna-tarsus1 {np.linalg.norm(rel(f"{leg}_tarsus1") - ant) * 1000:.0f} µm')
            d.qpos[adr] = x0
    out = HERE / 'grooming_poses.json'
    out.write_text(json.dumps(dict(note='foreleg antennal-grooming poses from grooming_ik.py (IK on NeuroMechFly); '
                                        'scripted motor program gated by aDN1/aDN2 - simplified approximation',
                                   sweep_hz=6.0, poses=poses), indent=1))
    print('wrote', out)


if __name__ == '__main__':
    main()
