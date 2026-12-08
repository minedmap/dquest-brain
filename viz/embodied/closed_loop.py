#!/usr/bin/env python
"""Phase 2, step 2 (closed loop): whole-brain LIF <-> NeuroMechFly body, exchanged every --chunk-ms (10-20 ms).

Loop, per chunk k:
  1. brain: run the NumPy LIF (lif.py, spike-identical to Brian2, validate_lif.py) for one chunk; the Poisson rate of
     the stimulated sensory group is set from what the body sensed at the end of chunk k-1
  2. body: run flygym for the same chunk; the decoder (body.py) reads the chunk's spikes -> proboscis / walking /
     turning / antennal grooming
  3. sense (scenario):
     sugar  a leg touching the ground inside the sugar zone (flygym ground-contact sensors) -> 21 sugar GRNs at 150 Hz
     forage flygym compound eyes (721 ommatidia/eye): number of dark-object ommatidia per eye -> Poisson rate of that
            side's LC9/LC31a/LC31b/LCe04 visual projection neurons (stands in for optic-lobe processing, which the
            LIF cannot do from photoreceptors: photoreceptor input reaches no DN, see stim_screen results). The
            encoding ADAPTS (--lc-adapt-ms): drive = gain * (coverage - slowly adapting baseline), so a growing
            (approached) image drives the LCs and a static one does not -- an assumption about the sensory code;
            legs touching the ground inside the dark food droplet -> 21 sugar GRNs at 150 Hz. Walking = brain only.
     dust   dust on the left antenna -> the 146 left JO neurons of Shiu et al. 2024 (JON_CE + JON_F + JON_D_m) at 220 Hz;
            foreleg tarsi passing within --wipe-radius of the dust wipe it off (geometric contact), which ends the input
  So the body lags the brain by one chunk (sensorimotor latency = chunk length).

SIMPLIFICATIONS (README):
  * sugar: tarsal contact is a proxy for the 21 *labellar* sugar GRNs (tarsal GRNs project to the VNC, not modelled).
    Walking is an EXTERNAL constant drive (--walk-drive) plus the decoded DN drive: sugar recruits no walking DN.
  * dust: JO neurons respond to antennal deflection; here "dust present" simply switches their Poisson input on.
    Grooming is a scripted foreleg program (grooming_ik.py) gated by the brain's aDN1/aDN2 (decoder).

Outputs (--out stem): <stem>.mp4 (body + HUD + close-up), <stem>.parquet (spikes, results/ format), <stem>.json.
usage: .venv-fly/bin/python viz/embodied/closed_loop.py --scenario dust --out viz/embodied/out/closed_loop_dust
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from body import PROBOSCIS_EXTENDED, Decoder, GroomingProgram, descending_signal, pick_gl  # noqa: E402
from replay_open_loop import Overlay, make_world_and_sim  # noqa: E402

SCENARIOS = {
    'sugar': dict(group='sugar', rate=150.0, walk_drive=0.9, t_total_ms=1600.0),
    'dust': dict(group='JON_all', rate=220.0, walk_drive=0.0, t_total_ms=1500.0),
    # brain-driven walking: compound eyes -> LC9/LC31a/LC31b/LCe04 (strongest visual inputs to DNp09/P9 in the
    # connectome) -> DNp09 / DNa01 / DNa02 -> CPG; food contact -> sugar GRNs -> MN9. No external walking drive.
    'forage': dict(group='sugar', rate=150.0, walk_drive=0.0, t_total_ms=2500.0, vision=True, chunk_ms=20.0),
}
LC_TYPES = 'LC9|LC31a|LC31b|LCe04'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', choices=list(SCENARIOS), default='sugar')
    ap.add_argument('--t-total-ms', type=float)
    ap.add_argument('--chunk-ms', type=float, help='brain/body exchange period (10-20 ms; default 10, forage 20)')
    ap.add_argument('--food', type=float, nargs=3, default=[6.0, 2.0, 1.5], metavar=('X', 'Y', 'R'),
                    help='forage: dark food droplet centre and radius in mm')
    ap.add_argument('--lc-max', type=float, default=100.0, help='forage: LC rate at full visual drive (Hz)')
    ap.add_argument('--lc-sat', type=float, default=6.0, help='forage: dark ommatidia per eye giving full drive')
    ap.add_argument('--dark-thr', type=float, default=0.04, help='forage: ommatidium readout below this = object')
    ap.add_argument('--lc-adapt-ms', type=float, default=250.0,
                    help='forage: LC sensory adaptation time constant (0 = none); LC drive = coverage - adapted baseline')
    ap.add_argument('--lc-gain', type=float, default=2.0, help='forage: gain on the adapted (transient) drive')
    ap.add_argument('--rate', type=float, help='Poisson rate of the sensory group while gated on (Hz)')
    ap.add_argument('--zone', type=float, nargs=3, default=[5.0, 0.0, 2.0], metavar=('X', 'Y', 'R'),
                    help='sugar zone centre and radius in mm (fly starts at the origin facing +x)')
    ap.add_argument('--walk-drive', type=float, help='EXTERNAL forward drive (not brain-derived)')
    ap.add_argument('--wipe-radius', type=float, default=0.20, help='mm; foreleg tarsus closer than this wipes dust')
    ap.add_argument('--wipe-ms', type=float, default=250.0, help='ms of tarsus contact needed to remove the dust')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--speed', type=float, default=0.25)
    ap.add_argument('--fps', type=int, default=60)
    ap.add_argument('--w', type=int, default=820)
    ap.add_argument('--h', type=int, default=1000)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    sc = SCENARIOS[a.scenario]
    a.chunk_ms = a.chunk_ms or sc.get('chunk_ms', 10.0)
    forage = a.scenario == 'forage'
    t_total = a.t_total_ms or sc['t_total_ms']
    rate_on = a.rate if a.rate is not None else sc['rate']
    walk_drive = a.walk_drive if a.walk_drive is not None else sc['walk_drive']
    out = a.out or HERE / 'out' / f'closed_loop_{a.scenario}'
    gl = pick_gl()
    import mujoco as mj
    from flygym.compose import ActuatorType
    from flygym_demo.complex_terrain import CPGController, PreprogrammedSteps, make_tripod_cpg_network
    from lif import ShiuLIF
    import stim_groups as G
    from stim_screen import resolve

    brain = ShiuLIF(seed=a.seed)
    stim = G.to_idx(resolve(sc['group']))
    lc_l = G.to_idx(resolve(f'ann:type_783={LC_TYPES}:left')) if forage else []
    lc_r = G.to_idx(resolve(f'ann:type_783={LC_TYPES}:right')) if forage else []
    n_s, n_l = len(stim), len(lc_l)
    brain.set_poisson(stim + lc_l + lc_r, 0.0)   # one Poisson population; per-neuron rates set each chunk
    brain.reset()

    fly, leg_dofs, prob_dofs, sim, cam = make_world_and_sim(
        (a.h, a.w), sugar_zone=tuple(a.zone) if a.scenario == 'sugar' else None, dust=a.scenario == 'dust',
        vision=forage, food=tuple(a.food) if forage else None,
        sky=((0.42, 0.46, 0.52), (0.20, 0.22, 0.26)) if forage else ((0.10, 0.12, 0.16), (0.0, 0.0, 0.0)))
    dt_ms = sim.timestep * 1000.0
    assert abs(dt_ms - brain.p['dt']) < 1e-9, 'brain and body must share dt'
    chunk = int(round(a.chunk_ms / dt_ms))
    n_chunks = int(np.ceil(t_total / a.chunk_ms))
    dec = Decoder.from_table()
    dec.dt_ms = dt_ms
    keep = set(dec.all_indices())

    pre = PreprogrammedSteps()
    cpg = make_tripod_cpg_network(timestep=sim.timestep, intrinsic_amplitude=0.0, seed=a.seed)
    base_freq = cpg.intrinsic_freqs.copy()
    ctrl = CPGController(cpg_network=cpg, preprogrammed_steps=pre, output_dof_order=leg_dofs)
    stand = pre.default_pose_by_dof_order(leg_dofs)
    groom = GroomingProgram(leg_dofs, stand)
    ext = np.array([PROBOSCIS_EXTENDED[d.name] for d in prob_dofs])
    sim.reset()
    sim.set_actuator_inputs(fly.name, ActuatorType.POSITION, np.concatenate([stand, np.zeros(len(prob_dofs))]))
    sim.set_leg_adhesion_states(fly.name, np.ones(6, bool))
    sim.warmup()
    renderer = mj.Renderer(sim.mj_model, a.h, a.w)
    pip_w = int(a.w * 0.5) // 2 * 2
    pip_r = mj.Renderer(sim.mj_model, int(pip_w * 0.8) // 2 * 2, pip_w)
    overlay = Overlay(a.w, a.h)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{a.w}x{a.h}', '-r', str(a.fps), '-i', '-', '-c:v', 'libx264', '-preset', 'medium',
                           '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', f'{out}.mp4'],
                          stdin=subprocess.PIPE)
    frame_dt_steps = a.speed / a.fps * 1000.0 / dt_ms
    next_frame, n_frame = 0.0, 0
    segs = [s.name for s in fly.get_bodysegs_order()]
    thorax = segs.index('c_thorax')
    tarsi = [segs.index(f'{leg}_tarsus{k}') for leg in ('lf', 'rf') for k in range(1, 6)]
    dust_gid = mj.mj_name2id(sim.mj_model, mj.mjtObj.mjOBJ_GEOM, f'{fly.name}/dust') if a.scenario == 'dust' else -1
    dust, min_d = 1.0, np.inf
    dust_r0 = float(sim.mj_model.geom_size[dust_gid, 0]) if dust_gid >= 0 else 0.0
    zx, zy, zr = a.zone
    rate = rate_on if a.scenario == 'dust' else 0.0   # dust is on the antenna from the start
    lc_rate = np.zeros(2)                               # forage: left / right LC rates (Hz)
    n_dark = np.zeros(2, int)
    lc_base = np.zeros(2)                               # forage: adapted baseline of the visual coverage signal

    def lc_from_eyes():
        om = sim.get_ommatidia_readouts(fly.name)
        nd = np.array([(om[e].mean(1) < a.dark_thr).sum() for e in (0, 1)])
        cov = np.minimum(1.0, nd / a.lc_sat)
        if a.lc_adapt_ms > 0:
            drive = np.clip(a.lc_gain * (cov - lc_base), 0.0, 1.0)
            lc_base[:] += (cov - lc_base) * min(1.0, a.chunk_ms / a.lc_adapt_ms)
        else:
            drive = cov
        return nd, a.lc_max * drive

    if forage:
        fx, fy, fr = a.food
        n_dark, lc_rate = lc_from_eyes()
    prob_act = 0.0
    spike_rows, log, t0 = [], [], time.time()
    for k in range(n_chunks):
        # 1. brain chunk with the current sensory drive
        brain.poi_rate[:n_s] = rate
        brain.poi_rate[n_s:n_s + n_l] = lc_rate[0]
        brain.poi_rate[n_s + n_l:] = lc_rate[1]
        rate_used, lc_used = rate, lc_rate.copy()
        chunk_spikes = []
        for _ in range(chunk):
            s = brain.step()
            if len(s):
                spike_rows.append((brain.n - 1, s))
            chunk_spikes.append({int(i): 1 for i in s if int(i) in keep})
        # 2. body chunk driven by the decoded spikes
        for j in range(chunk):
            step = k * chunk + j
            dec.step(chunk_spikes[j])
            cmd = dec.commands()
            prob_act += (cmd['proboscis'] - prob_act) * dt_ms / 30.0
            sig = descending_signal(dict(cmd, drive=float(np.clip(cmd['drive'] + walk_drive, -1, 1))))
            cpg.intrinsic_amps = np.repeat(np.abs(sig), 3)
            cpg.intrinsic_freqs = base_freq * np.repeat(np.where(sig >= 0, 1.0, -1.0), 3)
            act = ctrl.step()
            legs = groom.blend(act.joint_angles, cmd['groom'], step * sim.timestep)
            sim.set_actuator_inputs(fly.name, ActuatorType.POSITION, np.concatenate([legs, prob_act * ext]))
            sim.set_leg_adhesion_states(fly.name, groom.adhesion(act.adhesion_onoff, cmd['groom']))
            if dust_gid >= 0 and dust > 0:  # wiping: foreleg tarsi near the dust
                dpos = sim.mj_data.geom_xpos[dust_gid]
                dmin = float(np.min(np.linalg.norm(sim.get_body_positions(fly.name)[tarsi] - dpos, axis=1)))
                min_d = min(min_d, dmin)
                if dmin < a.wipe_radius:
                    dust -= dt_ms / a.wipe_ms
                    sim.mj_model.geom_size[dust_gid, 0] = dust_r0 * max(dust, 0.0) ** 0.5   # shrinks as it is wiped
                    if dust <= 0:
                        sim.mj_model.geom_rgba[dust_gid, 3] = 0.0
            if step >= next_frame:
                renderer.update_scene(sim.mj_data, camera=cam)
                if forage:
                    extra = (f'eyes: dark ommatidia L {n_dark[0]} R {n_dark[1]} -> LC {lc_used[0]:.0f}/{lc_used[1]:.0f} Hz | '
                             f'food contact: {"GRNs " + str(int(rate_used)) + " Hz" if rate_used > 0 else "no"}')
                elif a.scenario == 'dust':
                    extra = (f'dust on left antenna ({100 * max(dust, 0):.0f}%) -> JO neurons {int(rate)} Hz' if dust > 0
                             else 'antenna clean -> JO input off')
                else:
                    extra = f'sugar zone: {"legs in -> GRNs " + str(int(rate)) + " Hz" if rate > 0 else "not touching"}'
                pip_r.update_scene(sim.mj_data, camera=sim.headcam)
                ff.stdin.write(np.ascontiguousarray(overlay.draw(renderer.render(), step * dt_ms, dec.rates(), cmd, extra,
                                                                 pip=pip_r.render())).tobytes())
                n_frame += 1
                next_frame += frame_dt_steps
            sim.step()
        # 3. sense
        if forage:
            found, _, _, cpos, _, _ = sim.get_ground_contact_info(fly.name)
            inside = (found > 0) & (np.hypot(cpos[:, 0] - fx, cpos[:, 1] - fy) < fr)
            rate, gate = (rate_on if inside.any() else 0.0), int(inside.sum())
            n_dark, lc_rate = lc_from_eyes()
        elif a.scenario == 'sugar':
            found, _, _, cpos, _, _ = sim.get_ground_contact_info(fly.name)
            inside = (found > 0) & (np.hypot(cpos[:, 0] - zx, cpos[:, 1] - zy) < zr)
            rate, gate = (rate_on if inside.any() else 0.0), int(inside.sum())
        else:
            rate, gate = (rate_on if dust > 0 else 0.0), round(max(dust, 0.0), 3)
        xyz = sim.get_body_positions(fly.name)[thorax]
        r = dec.rates()
        cmd_now = dec.commands()
        log.append(dict(chunk=k, t_ms=round((k + 1) * a.chunk_ms, 2), rate_hz=rate_used, gate=gate, next_rate_hz=rate,
                        lc_hz=[round(float(x), 1) for x in lc_used], n_dark=[int(x) for x in n_dark],
                        dnp09_hz=[round(x, 1) for x in r['forward']], drive=round(cmd_now['drive'], 3),
                        turn=round(cmd_now['turn'], 3),
                        thorax_xyz=[round(float(x), 3) for x in xyz], mn9_hz=round(r['proboscis'][0], 1),
                        groom_hz=round(max(r['groom']), 1), groom_cmd=round(dec.commands()['groom'], 3),
                        proboscis_act=round(prob_act, 3)))
        if k % 20 == 0:
            print(f'  t={(k + 1) * a.chunk_ms:6.0f} ms  x={xyz[0]:5.2f} y={xyz[1]:5.2f} mm  gate {gate}  input {rate:.0f} Hz  '
                  f'{"dark L/R %d/%d LC %.0f/%.0f Hz DNp09 %.0f/%.0f Hz drive %.2f turn %.2f  " % (*n_dark, *lc_rate, *r["forward"], cmd_now["drive"], cmd_now["turn"]) if forage else ""}'
                  f'MN9 {r["proboscis"][0]:5.1f} Hz  aDN {max(r["groom"]):5.1f} Hz  '
                  f'{"dust %.2f (min tarsus dist %.3f mm)" % (max(dust, 0), min_d) if a.scenario == "dust" else ""}'
                  f'  ({time.time() - t0:.0f} s)', flush=True)
    ff.stdin.close()
    ff.wait()
    steps = np.concatenate([np.full(len(s), n) for n, s in spike_rows]) if spike_rows else np.zeros(0)
    idx = np.concatenate([s for _, s in spike_rows]) if spike_rows else np.zeros(0, int)
    pd.DataFrame(dict(t=steps * dt_ms / 1000.0, trial=0, flywire_id=brain.ids[idx.astype(int)])).assign(
        exp_name=out.name).to_parquet(f'{out}.parquet')
    Path(f'{out}.json').write_text(json.dumps(dict(
        scenario=a.scenario, group=sc['group'], rate_hz=rate_on, walk_drive_external=walk_drive,
        lc_types=LC_TYPES if forage else None,
        args={k: str(v) for k, v in vars(a).items()}, t_total_ms=t_total, gl=gl, chunks=log)))
    on = [c['t_ms'] - a.chunk_ms for c in log if c['rate_hz'] > 0]
    print(f'wrote {out}.mp4 ({n_frame} frames), .parquet ({len(idx)} spikes), .json; input on for {len(on)} chunks'
          f'{f" ({on[0]:.0f}-{on[-1]:.0f} ms)" if on else ""}; {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
