#!/usr/bin/env python
"""Phase 2, step 1 (open loop): replay precomputed spikes of the whole-brain LIF model through the decoder
(body.py) to drive NeuroMechFly v2 (flygym 2.1.1, MuJoCo), and render the body video.

Video timing matches the brain render (viz/render): frame k shows sim time k * speed / fps, so with the same
--speed/--fps the two videos line up frame for frame.

usage (from the repo root):
  .venv-fly/bin/python viz/embodied/replay_open_loop.py results/p4_real/persist_real.parquet --trial 0 \
      --out viz/embodied/out/persist_real_trial0_body.mp4
Writes <out>.mp4 and <out>.json (per-frame decoder rates/commands and proboscis angles).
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
from body import (PROBOSCIS_EXTENDED, ROOT, Decoder, GroomingProgram, build_fly, descending_signal,  # noqa: E402
                  pick_gl)

COMP = ROOT / 'Drosophila_brain_model' / '2023_03_23_completeness_630_final.csv'


def load_spikes(parquet: Path, trial: int, keep: list[int], dt_ms: float, n_steps: int) -> list[dict[int, int]]:
    ids = pd.read_csv(COMP, index_col=0).index.to_numpy(np.int64)
    fly2i = pd.Series(np.arange(len(ids)), index=ids)
    df = pd.read_parquet(parquet, columns=['t', 'trial', 'flywire_id'])
    df = df[df.trial == trial]
    idx = fly2i.reindex(df.flywire_id.to_numpy()).to_numpy()
    step = np.floor(df.t.to_numpy() * 1000.0 / dt_ms + 1e-6).astype(int)
    sel = np.isin(idx, keep) & (step < n_steps)
    out: list[dict[int, int]] = [dict() for _ in range(n_steps)]
    for s, i in zip(step[sel], idx[sel].astype(int)):
        out[s][i] = out[s].get(i, 0) + 1
    return out


def make_world_and_sim(cam_res: tuple[int, int], sugar_zone: tuple[float, float, float] | None = None,
                       dust: bool = False, vision: bool = False, food: tuple[float, float, float] | None = None,
                       sky: tuple = ((0.10, 0.12, 0.16), (0.0, 0.0, 0.0)),
                       food_rgba: tuple = (0.05, 0.03, 0.02, 1.0)):
    """Dark-sky flat ground, fly, look-at tracking cameras; optional sugar zone disc (x, y, radius mm, visual only) and
    a dust particle on the left arista (visual only; JO input is gated by it in closed_loop.py)."""
    from flygym import Simulation
    from flygym.compose import FlatGroundWorld
    from flygym.utils.math import Rotation3D
    from flygym.utils.mjcf import add_texture, add_material, GEOM_TYPES

    class DarkGroundWorld(FlatGroundWorld):
        def _add_skybox(self):
            add_texture(self.mjcf_root, name='skybox', type='skybox', builtin='gradient', rgb1=sky[0],
                        rgb2=sky[1], width=256, height=1536)

    fly, leg_dofs, prob_dofs = build_fly(vision=vision)
    if dust:
        from flygym.anatomy import BodySegment
        arista = fly.bodyseg_to_mjcfbody[BodySegment('l_arista')]
        arista.add_geom(type=GEOM_TYPES['sphere'], name='dust', size=(0.075, 0, 0), pos=(0.0, 0.03, 0.0),
                        rgba=(0.86, 0.84, 0.78, 1.0), contype=0, conaffinity=0,
                        density=0.0)  # visual only: default density in flygym's mm units would tip the fly over
    # camera: 3/4 front-side view of the whole fly, head and proboscis in the foreground (thorax frame, mm)
    pos, target = np.array([4.6, -6.4, 0.9]), np.array([-0.1, 0.0, -0.45])
    f = (target - pos) / np.linalg.norm(target - pos)
    right = np.cross(f, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, f)
    fly.add_tracking_camera(name='bodycam', pos_offset=tuple(pos), rotation=Rotation3D('xyaxes', (*right, *up)),
                            fovy=36.0)
    # close-up of head, antennae, forelegs and proboscis (picture-in-picture)
    hp, ht = np.array([2.3, 1.6, 0.45]), np.array([0.42, 0.0, -0.10])  # front-left: sees the left antenna
    f = (ht - hp) / np.linalg.norm(ht - hp)
    r2 = np.cross(f, [0, 0, 1.0]); r2 /= np.linalg.norm(r2)
    fly.add_tracking_camera(name='headcam', pos_offset=tuple(hp), rotation=Rotation3D('xyaxes', (*r2, *np.cross(r2, f))),
                            fovy=30.0)
    world = DarkGroundWorld()
    if sugar_zone is not None:
        x, y, r = sugar_zone
        add_material(world.mjcf_root, name='sugar', rgba=(1.0, 0.85, 0.2, 0.55))
        world.mjcf_root.worldbody.add_geom(type=GEOM_TYPES['cylinder'], name='sugar_zone', material='sugar',
                                           pos=(x, y, 0.002), size=(r, 0.002, 0), contype=0, conaffinity=0)
    if food is not None:  # dark sugar-syrup droplet: low glossy dome (visual target, no collision); x, y, radius mm
        fx, fy, fr = food
        add_material(world.mjcf_root, name='food', rgba=food_rgba, specular=0.9, shininess=0.9,
                     reflectance=0.15)
        world.mjcf_root.worldbody.add_geom(type=GEOM_TYPES['ellipsoid'], name='food_droplet', material='food',
                                           pos=(fx, fy, 0.0), size=(fr, fr, 0.22), contype=0, conaffinity=0)
    world.add_fly(fly, [0, 0, 0.5], Rotation3D('quat', [1, 0, 0, 0]))
    sim = Simulation(world)
    h, w = cam_res
    sim.mj_model.vis.global_.offwidth = max(int(sim.mj_model.vis.global_.offwidth), w)
    sim.mj_model.vis.global_.offheight = max(int(sim.mj_model.vis.global_.offheight), h)
    names = [sim.mj_model.camera(i).name for i in range(sim.mj_model.ncam)]
    cam = next(n for n in names if n.endswith('bodycam'))
    sim.headcam = next(n for n in names if n.endswith('headcam'))
    return fly, leg_dofs, prob_dofs, sim, cam


class Overlay:
    """Small text/bar HUD drawn into the body frames (decoder state)."""

    def __init__(self, w: int, h: int):
        import matplotlib
        from PIL import ImageFont
        font = str(Path(matplotlib.get_data_path()) / 'fonts' / 'ttf' / 'DejaVuSans.ttf')
        self.f = ImageFont.truetype(font, max(14, w // 40))
        self.fs = ImageFont.truetype(font, max(12, w // 52))
        self.w, self.h = w, h

    def draw(self, rgb: np.ndarray, t_ms: float, rates: dict, cmd: dict, extra: str = '',
             pip: np.ndarray | None = None, pip_label: str = 'close-up: antennae, forelegs, proboscis') -> np.ndarray:
        from PIL import Image, ImageDraw
        im = Image.fromarray(rgb)
        d = ImageDraw.Draw(im, 'RGBA')
        if pip is not None:  # picture-in-picture, bottom right
            ph, pw = pip.shape[:2]
            x0p, y0p = self.w - pw - 14, self.h - ph - 14
            d.rectangle([x0p - 3, y0p - 26, x0p + pw + 2, y0p + ph + 2], fill=(10, 12, 18, 230), outline=(120, 130, 150))
            im.paste(Image.fromarray(pip), (x0p, y0p))
            d.text((x0p + 6, y0p - 23), pip_label, font=self.fs, fill=(220, 226, 236))
        x0, y0, bw = 16, 14, int(self.w * 0.34)
        d.rectangle([8, 8, x0 + bw + 190, y0 + 178], fill=(0, 0, 0, 150))
        d.text((x0, y0), f'NeuroMechFly v2 · body   t = {t_ms:6.1f} ms', font=self.f, fill=(230, 236, 245))
        rows = [
            ('MN9 → proboscis', rates['proboscis'][0], cmd['proboscis'], (255, 90, 80)),
            ('P9/DNp09 − MDN → walk', 0.5 * (sum(rates['forward']) - sum(rates['backward'])), cmd['drive'], (251, 146, 60)),
            ('DNa01/02 L−R → turn', rates['turn'][0] - rates['turn'][1], cmd['turn'], (250, 204, 21)),
            ('aDN1/aDN2 → groom', max(rates['groom']), cmd['groom'], (74, 222, 128)),
        ]
        for k, (name, hz, level, col) in enumerate(rows):
            y = y0 + 34 + 34 * k
            d.text((x0, y), f'{name}', font=self.fs, fill=(200, 208, 222))
            d.text((x0 + bw + 10, y + 15), f'{hz:5.0f} Hz', font=self.fs, fill=(160, 170, 190))
            d.rectangle([x0, y + 18, x0 + bw, y + 28], outline=(90, 100, 120))
            if level >= 0:
                d.rectangle([x0, y + 18, x0 + int(bw * min(1, level)), y + 28], fill=col)
            else:
                d.rectangle([x0 + int(bw * (1 + max(-1, level))), y + 18, x0 + bw, y + 28], fill=(96, 165, 250))
        if extra:
            d.text((x0, y0 + 34 + 34 * 4 + 2), extra, font=self.fs, fill=(253, 224, 71))
        return np.asarray(im)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('parquet', type=Path)
    ap.add_argument('--trial', type=int, default=0)
    ap.add_argument('--t-total-ms', type=float, default=1000.0)
    ap.add_argument('--speed', type=float, default=0.1, help='video playback speed (sim/real), as in viz/render')
    ap.add_argument('--fps', type=int, default=60)
    ap.add_argument('--w', type=int, default=820)
    ap.add_argument('--h', type=int, default=1000)
    ap.add_argument('--out', type=Path, default=HERE / 'out' / 'body.mp4')
    ap.add_argument('--food', type=float, nargs=3, default=[1.05, 0.0, 0.28], metavar=('X', 'Y', 'R'),
                    help='visible sugar droplet under the head (mm, visual only); R=0 to omit')
    a = ap.parse_args()
    gl = pick_gl()
    import mujoco as mj
    from flygym.compose import ActuatorType
    from flygym_demo.complex_terrain import CPGController, PreprogrammedSteps, make_tripod_cpg_network

    fly, leg_dofs, prob_dofs, sim, cam = make_world_and_sim((a.h, a.w), food=tuple(a.food) if a.food[2] > 0 else None,
                                                            food_rgba=(0.85, 0.55, 0.12, 0.85))  # amber sugar drop
    dt_ms = sim.timestep * 1000.0
    n_steps = int(round(a.t_total_ms / dt_ms)) + 1
    dec = Decoder.from_table()
    dec.dt_ms = dt_ms
    spikes = load_spikes(a.parquet, a.trial, dec.all_indices(), dt_ms, n_steps)
    print(f'GL={gl}  dt={dt_ms} ms  steps={n_steps}  decoder neurons={len(dec.all_indices())}  '
          f'decoder spikes={sum(sum(s.values()) for s in spikes)}', flush=True)

    pre = PreprogrammedSteps()
    cpg = make_tripod_cpg_network(timestep=sim.timestep, intrinsic_amplitude=0.0, seed=0)
    base_freq = cpg.intrinsic_freqs.copy()
    ctrl = CPGController(cpg_network=cpg, preprogrammed_steps=pre, output_dof_order=leg_dofs)
    stand = pre.default_pose_by_dof_order(leg_dofs)
    ext = np.array([PROBOSCIS_EXTENDED[d.name] for d in prob_dofs])
    groom = GroomingProgram(leg_dofs, stand)
    jorder = [d.name for d in fly.get_jointdofs_order()]
    prob_q = [jorder.index(d.name) for d in prob_dofs]

    sim.reset()
    sim.set_actuator_inputs(fly.name, ActuatorType.POSITION, np.concatenate([stand, np.zeros(len(prob_dofs))]))
    sim.set_leg_adhesion_states(fly.name, np.ones(6, bool))
    sim.warmup()
    renderer = mj.Renderer(sim.mj_model, a.h, a.w)
    pip_w = int(a.w * 0.5) // 2 * 2
    pip_r = mj.Renderer(sim.mj_model, int(pip_w * 0.8) // 2 * 2, pip_w)
    overlay = Overlay(a.w, a.h)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{a.w}x{a.h}', '-r', str(a.fps), '-i', '-', '-c:v', 'libx264', '-preset', 'medium',
                           '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(a.out)], stdin=subprocess.PIPE)
    frame_dt_ms = a.speed / a.fps * 1000.0
    n_frames = int(np.floor(a.t_total_ms / frame_dt_ms + 1e-9)) + 1
    frame_steps = {int(round(k * frame_dt_ms / dt_ms)): k for k in range(n_frames)}
    prob_act = 0.0
    log, t0 = [], time.time()
    for i in range(n_steps):
        dec.step(spikes[i])
        cmd = dec.commands()
        # proboscis: first-order "muscle" activation (tau 30 ms) towards the MN9 level
        prob_act += (cmd['proboscis'] - prob_act) * dt_ms / 30.0
        sig = descending_signal(cmd)
        cpg.intrinsic_amps = np.repeat(np.abs(sig), 3)
        cpg.intrinsic_freqs = base_freq * np.repeat(np.where(sig >= 0, 1.0, -1.0), 3)
        act = ctrl.step()
        legs = groom.blend(act.joint_angles, cmd['groom'], i * sim.timestep)   # aDN1/aDN2 -> foreleg sweep
        sim.set_actuator_inputs(fly.name, ActuatorType.POSITION, np.concatenate([legs, prob_act * ext]))
        sim.set_leg_adhesion_states(fly.name, groom.adhesion(act.adhesion_onoff, cmd['groom']))
        if i in frame_steps:
            renderer.update_scene(sim.mj_data, camera=cam)
            rgb = renderer.render()
            t_ms = i * dt_ms
            rates = dec.rates()
            pip_r.update_scene(sim.mj_data, camera=sim.headcam)
            rgb = overlay.draw(rgb, t_ms, rates, cmd, pip=pip_r.render())
            ff.stdin.write(np.ascontiguousarray(rgb).tobytes())
            q = sim.get_joint_angles(fly.name)
            log.append(dict(frame=frame_steps[i], t_ms=round(t_ms, 3), rates={k: [round(x, 2) for x in v] for k, v in rates.items()},
                            cmd={k: round(v, 4) for k, v in cmd.items()}, proboscis_act=round(prob_act, 4),
                            proboscis_qpos=[round(float(q[j]), 4) for j in prob_q]))
            if frame_steps[i] % 60 == 0:
                print(f'  frame {frame_steps[i]}/{n_frames}  t={t_ms:.1f} ms  MN9 {rates["proboscis"][0]:.0f} Hz  '
                      f'proboscis {prob_act:.2f}  drive {cmd["drive"]:.2f}  ({time.time() - t0:.0f} s)', flush=True)
        sim.step()
    ff.stdin.close()
    ff.wait()
    a.out.with_suffix('.json').write_text(json.dumps(dict(source=str(a.parquet), trial=a.trial, speed=a.speed, fps=a.fps,
                                                          gl=gl, frames=log)))
    print(f'wrote {a.out} ({n_frames} frames) in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
