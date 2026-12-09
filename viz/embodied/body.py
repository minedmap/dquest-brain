"""NeuroMechFly v2 body (flygym 2.1.1) with walking legs + an actuated proboscis, and the brain -> body decoder.

THE DECODER IS A SIMPLIFIED APPROXIMATION. The Shiu et al. (2024) LIF model has no motor periphery; here a handful of
identified neurons (table: decoder_neurons.csv, built by decoder_ids.py) are read out as firing rates and mapped onto
body commands by hand-chosen rules:
  * proboscis  MN9 rate -> extension level -> pitch of the head-rostrum and rostrum-haustellum joints
  * walking    DNp09 (P9; forward) minus MDN (backward) -> CPG amplitude (flygym_demo tripod CPG + preprogrammed steps)
  * turning    DNa01 + DNa02, left minus right -> left/right CPG amplitude asymmetry (turn towards the active side)
  * grooming   aDN1 (FlyWire DNg62) + aDN2 (DNge078), root IDs from Shiu et al. 2024 figures.ipynb -> scripted foreleg
               antennal sweep (poses from grooming_ik.py: IK on the NeuroMechFly body, 6 Hz between two IK poses)
Rates are spike trains filtered with an exponential kernel, divided by a saturation rate and clipped to [0, 1].
Muscles, motor pools, VNC circuits and proprioceptive feedback are not modelled.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


def pick_gl() -> str:
    """MUJOCO_GL=cgl on macOS; elsewhere egl if it works on this machine, else osmesa (software)."""
    if os.environ.get('MUJOCO_GL'):
        return os.environ['MUJOCO_GL']
    if sys.platform == 'darwin':
        os.environ['MUJOCO_GL'] = 'cgl'
        return 'cgl'
    probe = ("import mujoco;m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type=\"sphere\" size=\".1\"/>"
             "</worldbody></mujoco>');r=mujoco.Renderer(m,8,8);d=mujoco.MjData(m);r.update_scene(d);r.render()")
    for gl in ('egl', 'osmesa'):
        env = dict(os.environ, MUJOCO_GL=gl, PYOPENGL_PLATFORM=gl)
        if subprocess.run([sys.executable, '-c', probe], env=env, capture_output=True, timeout=120).returncode == 0:
            os.environ['MUJOCO_GL'] = os.environ['PYOPENGL_PLATFORM'] = gl
            return gl
    raise RuntimeError('neither EGL nor OSMesa rendering works (install libosmesa6)')


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROBOSCIS_DOFS = ['c_head-c_rostrum-pitch', 'c_rostrum-c_haustellum-pitch']
# extension pose (rad) relative to neutral; signs found by rendering side views (README): the rostrum swings
# down and forward and the haustellum unfolds (negative rostrum pitch folds it into the head instead)
PROBOSCIS_EXTENDED = {'c_head-c_rostrum-pitch': -1.2, 'c_rostrum-c_haustellum-pitch': 1.0}


def build_fly(name: str = 'nmf', vision: bool = False):
    """Legs (position actuators + adhesion, as flygym_demo.make_locomotion_fly) + actuated proboscis."""
    from flygym.anatomy import (ActuatedDOFPreset, AnatomicalJoint, AxesSet, AxisOrder, BodySegment, JointPreset,
                                PASSIVE_TARSAL_LINKS, Skeleton)
    from flygym.compose import ActuatorType, KinematicPosePreset, NeuroMechFly

    axis = AxisOrder.YAW_PITCH_ROLL
    neutral = KinematicPosePreset.NEUTRAL.get_pose_by_axis_order(axis)
    joints = JointPreset.LEGS_ONLY.to_joint_list() + [
        AnatomicalJoint(BodySegment('c_thorax'), BodySegment('c_head'), AxesSet()),          # head rigid
        AnatomicalJoint(BodySegment('c_head'), BodySegment('c_rostrum'), AxesSet(['pitch'])),
        AnatomicalJoint(BodySegment('c_rostrum'), BodySegment('c_haustellum'), AxesSet(['pitch'])),
    ]
    skeleton = Skeleton(axis_order=axis, anatomical_joints=joints)
    fly = NeuroMechFly(name=name)
    mj_joints = fly.add_joints(skeleton, neutral_pose=neutral, stiffness=0.05, damping=0.06)
    for dof, j in mj_joints.items():
        if dof.child.link in PASSIVE_TARSAL_LINKS:
            j.stiffness[0], j.damping[0] = 7.5, 1e-2
    leg_dofs = [d for d in skeleton.iter_jointdofs() if d.child.is_leg() and d.child.link not in PASSIVE_TARSAL_LINKS]
    fly.add_actuators(leg_dofs, ActuatorType.POSITION, neutral_input=neutral, kp=45.0, forcerange=(-65.0, 65.0))
    prob_dofs = [d for d in skeleton.iter_jointdofs() if d.name in PROBOSCIS_DOFS]
    fly.add_actuators(prob_dofs, ActuatorType.POSITION, neutral_input={d.name: 0.0 for d in prob_dofs}, kp=8.0,
                      forcerange=(-20.0, 20.0))
    fly.add_leg_adhesion(gain=40.0)
    if vision:
        fly.add_vision()   # compound eyes (flygym retina: 721 ommatidia per eye, yellow/pale channels)
    fly.colorize()
    return fly, leg_dofs, prob_dofs


# ------------------------------------------------------------------------------------------------ decoder
@dataclass
class Channel:
    name: str
    indices_left: list[int]
    indices_right: list[int]
    r_sat: float            # Hz at which the command saturates
    tau_ms: float = 50.0    # rate filter


@dataclass
class Decoder:
    """Spike-driven readout: per-channel exponentially filtered rate (Hz), averaged over the channel's neurons."""
    channels: dict[str, Channel]
    dt_ms: float = 0.1
    state: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_table(cls, csv: Path = HERE / 'decoder_neurons.csv') -> 'Decoder':
        df = pd.read_csv(csv)
        df = df[df.in_model]
        sel = lambda ch, side=None: df[(df.channel == ch) & ((df.side == side) if side else True)].model_index.tolist()
        chans = {
            'proboscis': Channel('proboscis', sel('proboscis'), [], r_sat=80.0, tau_ms=40.0),
            'forward': Channel('forward', sel('walk_forward', 'left'), sel('walk_forward', 'right'), r_sat=100.0),
            'backward': Channel('backward', sel('walk_backward', 'left'), sel('walk_backward', 'right'), r_sat=100.0),
            'turn': Channel('turn', sel('turn', 'left'), sel('turn', 'right'), r_sat=100.0),
            'groom': Channel('groom', sel('groom', 'left'), sel('groom', 'right'), r_sat=40.0),
        }
        return cls(chans)

    def all_indices(self) -> list[int]:
        return sorted({i for c in self.channels.values() for i in c.indices_left + c.indices_right})

    def reset(self) -> None:
        self.state = {k: np.zeros(2) for k in self.channels}

    def step(self, spikes: dict[int, int]) -> None:
        """Advance by dt; `spikes` maps model index -> spike count in this step."""
        if not self.state:
            self.reset()
        for k, c in self.channels.items():
            a = np.exp(-self.dt_ms / c.tau_ms)
            nl = sum(spikes.get(i, 0) for i in c.indices_left) / max(1, len(c.indices_left))
            nr = sum(spikes.get(i, 0) for i in c.indices_right) / max(1, len(c.indices_right))
            # rate estimate (Hz): exp-filtered spike train / tau
            self.state[k] = self.state[k] * a + np.array([nl, nr]) * (1000.0 / c.tau_ms)

    def rates(self) -> dict[str, tuple[float, float]]:
        return {k: (float(v[0]), float(v[1])) for k, v in self.state.items()}

    def commands(self) -> dict[str, float]:
        """Normalised body commands in [-1, 1] (simplified, see module docstring)."""
        r, c = self.rates(), self.channels
        lvl = lambda k, side: min(1.0, r[k][side] / c[k].r_sat)
        prob = lvl('proboscis', 0)
        fwd = 0.5 * (lvl('forward', 0) + lvl('forward', 1))
        back = 0.5 * (lvl('backward', 0) + lvl('backward', 1))
        turn_lr = lvl('turn', 0) - lvl('turn', 1)                 # > 0: left DNs more active -> turn left
        # P9 also has an ipsilateral turning component (Bidaye et al. 2020)
        turn_lr += 0.5 * (lvl('forward', 0) - lvl('forward', 1))
        groom = max(lvl('groom', 0), lvl('groom', 1))   # JO input is one-sided -> one-sided aDN activity
        return dict(proboscis=prob, drive=float(np.clip(fwd - back, -1, 1)), turn=float(np.clip(turn_lr, -1, 1)),
                    groom=groom)


def descending_signal(cmd: dict[str, float], k_turn: float = 0.8) -> np.ndarray:
    """(left, right) CPG amplitude; negative = legs step backwards (as in flygym_demo's turning controller)."""
    d, t = cmd['drive'], cmd['turn']
    left = d * (1.0 - k_turn * max(t, 0.0))      # turning left: shorten left strides
    right = d * (1.0 - k_turn * max(-t, 0.0))
    return np.array([left, right])


class GroomingProgram:
    """Scripted antennal-grooming motor program for the forelegs (the model has no VNC): blends the CPG/stance targets
    of the forelegs towards an oscillation between the two IK poses of grooming_poses.json, weighted by the decoded
    aDN1/aDN2 level g in [0, 1]. Simplified approximation."""

    def __init__(self, leg_dofs, stand: np.ndarray, path: Path = HERE / 'grooming_poses.json'):
        import json
        P = json.loads(Path(path).read_text())
        self.hz = float(P['sweep_hz'])
        names = [d.name for d in leg_dofs]
        self.mask = np.array([n in P['poses']['up'] for n in names])
        self.up, self.down = stand.copy(), stand.copy()
        for k, n in enumerate(names):
            if self.mask[k]:
                self.up[k], self.down[k] = P['poses']['up'][n], P['poses']['down'][n]

    def blend(self, legs: np.ndarray, g: float, t_s: float) -> np.ndarray:
        if g <= 0.01:
            return legs
        ph = 0.5 - 0.5 * np.cos(2 * np.pi * self.hz * t_s)
        tgt = (1 - ph) * self.up + ph * self.down
        out = legs.copy()
        out[self.mask] = (1 - g) * legs[self.mask] + g * tgt[self.mask]
        return out

    @staticmethod
    def adhesion(adh: np.ndarray, g: float) -> np.ndarray:
        """Forelegs (lf, rf = legs 0 and 3 in flygym order) let go of the ground while grooming."""
        out = np.array(adh, bool).copy()
        if g > 0.3:
            out[[0, 3]] = False
        return out
