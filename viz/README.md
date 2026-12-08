# viz — 3D connectome viewer, embodied fly, video renders

Visualises this repo's whole-brain *Drosophila* LIF simulations (philshiu/Drosophila_brain_model, FlyWire snapshot
630, **127,400 neurons**, 14.7 M connected pairs) on the real connectome. Every neuron is a point at its soma, and 40
key neurons are drawn with their real FlyWire-630 arbors. Spikes flash, run along the strongest connections and out
along the arbors. A NeuroMechFly v2 body (flygym 2.1.1, MuJoCo) is driven by the spikes of identified motor and
descending neurons, in open loop (replay) and in closed loop (brain ⇄ body every 10–20 ms).

```
viz/
  prepare_assets.py      neuron positions/classes, brain + neuropil meshes, edges  -> web/public/data/
  fetch_skeletons.py     real FlyWire-630 morphology of the key circuit neurons     -> web/public/data/skeletons.*
  export_activity.py     spike parquet -> streamed per-frame sparse activity        -> web/public/data/activity/<name>/
  web/                   Three.js + Vite + TypeScript viewer: index.html (playback), live.html (live mode)
  live/server.py         live mode: NumPy LIF streamed over WebSocket
  render/                deterministic Playwright -> ffmpeg renders, split screens, comparison -> render/out/
  embodied/              flygym body + decoder, NumPy LIF (+ validation), stimulus screens, closed loop -> embodied/out/
```

## Setup

All paths assume the repo lives at `~/dquest-brain`, as the experiment scripts do. Tested on linux-arm64, 2 CPU cores,
no GPU, Node 22, ffmpeg 6.1.

```bash
cd ~/dquest-brain
.venv/bin/pip install -r viz/requirements.txt   # main venv (Python 3.14): trimesh, fast-simplification, tabulate, websockets
(cd viz/web && npm install)                     # three, lil-gui, vite, typescript
(cd viz/render && npm install)                  # playwright 1.64 (uses the cached chromium-headless-shell 1248)
# body: separate venv, Python 3.12 (flygym 2.x needs >=3.12,<3.16; MuJoCo 3.16). flygym_demo (CPG, preprogrammed
# steps) ships only in the source release, hence the tag tarball.
uv venv .venv-fly --python python3.12
VIRTUAL_ENV=.venv-fly uv pip install -r viz/embodied/requirements-fly.txt
```

## Run

```bash
# assets (downloads ~75 MB of pinned sources into viz/data/raw once)
.venv/bin/python viz/prepare_assets.py
.venv/bin/python viz/fetch_skeletons.py                       # 40 skeletons, ~1 min
# activity: any results/*.parquet (Brian2) or viz/embodied/out/lif_*.parquet (NumPy LIF) works
.venv/bin/python viz/export_activity.py results/sugar_n30.parquet --mode trial --trial 0
.venv/bin/python viz/export_activity.py results/sugar_n30.parquet --mode mean --bin-ms 2
.venv/bin/python viz/export_activity.py results/p4_real/persist_real.parquet       # sugar 0-500 ms, then off
.venv/bin/python viz/export_activity.py results/adu_r0.parquet --name unsigned_r0_trial0   # ~10 M spikes
# viewer -> http://localhost:5173/   (live mode: http://localhost:5173/live.html, see below)
cd viz/web && npm run dev
# all videos (1920x1080, 60 fps) -> viz/render/out/   (~1-1.5 h here; single videos: see the scripts)
viz/render/render_all.sh
```

Rendered videos (all six below) are attached to the [viz-v1 release](https://github.com/minedmap/dquest-brain/releases/tag/viz-v1):
`gh release download viz-v1 -D viz/render/out`.

| Video | Command (inside `render_all.sh`) | Content |
|---|---|---|
| `brain_only.mp4` | `cd viz/render && npm run render` | sugar_n30 trial 0, 1 s at 0.1× (10 s), cinematic camera |
| `embodied_split.mp4` | `viz/render/embodied.sh results/p4_real/persist_real.parquet 0` | open loop: MN9 → proboscis out at sugar ON, back after OFF |
| `embodied_groom_split.mp4` | `OUTNAME=… viz/render/embodied.sh viz/embodied/out/lif_groom_jo.parquet 0` | open loop: JO input 0–600 ms → aDN1/aDN2 → foreleg grooming |
| `closed_loop_dust_split.mp4` | `SCENARIO=dust RUN=1 viz/render/closed_loop.sh` | closed loop: dust on antenna → JO → aDN → sweeps wipe dust → stop |
| `closed_loop_forage_split.mp4` | `SCENARIO=forage RUN=1 viz/render/closed_loop.sh` | closed loop: eyes → LC → DNp09 walks the fly to food → stops → MN9 feeds |
| `compare_real_vs_rewired.mp4` | `.venv/bin/python viz/render/compare.py` | real vs rewired (seed 1), same stimulus, PSTHs + time to silence |

Other tools:
- `viz/embodied/stim_screen.py` (stimulus → descending-neuron screens) and `viz/embodied/run_lif.py` (LIF experiments
  as results-format parquets).
- `viz/embodied/grooming_ik.py` (foreleg grooming poses) and `viz/embodied/decoder_ids.py` (decoder neuron table).
- `viz/embodied/validate_lif.py` (LIF vs Brian2).
- `viz/render/bench.mjs` (frame cost), `screenshot.mjs`, `frames.mjs` and `livecheck.mjs` (visual checks).
- Every viewer setting is also a URL parameter, e.g. `?exp=…&speed=…&tau=…&bloom=…&exposure=…&cap=…&edges=…&cine=0&morph=0`.

## Viewer (index.html)

* All 127,400 neurons in **one `THREE.Points` draw call**. A shader samples a per-neuron activity texture (RG float:
  amplitude and time of the last spike).
  - A neuron rests at 12 % of its class colour and flashes on a spike, then decays as `exp(-Δt/τ)` (τ 30–80 ms
    slider). Additive blending.
  - **ACES filmic tone mapping** (exposure slider) and a **per-point brightness cap** keep dense regions resolvable.
    The pure-white fraction of the SEZ close-up went from 22 % to 0.1 %.
* **Edges:** one `LineSegments` draw holding 200,613 edges: the top 200k by synapse count, plus every shortest-path
  edge sugar GRNs → MN9, bitter GRNs → MN9 and JO → aDN1/aDN2.
  - When a presynaptic neuron spikes, a pulse runs pre → post timed by the 1.8 ms synaptic delay (slow-mo slider).
  - Edges with nothing to draw are culled in the vertex shader.
* **Real morphology:** FlyWire-630 skeletons of the 40 key neurons on the top paths sugar GRNs → MN9 and JO → aDN1/aDN2,
  drawn as glowing lines.
  - On every spike a pulse runs out from the soma along the arbor, using each vertex's path distance from the soma.
    The pulse speed (40 µm per sim-ms) is a visualisation setting; real conduction is about 1000 µm/ms.
  - All other neurons stay points.
* Brain shell and 78 neuropils with a Fresnel rim; bloom.
* **Labels:** projected each frame with collision avoidance (greedy, avoiding other labels and the HUD panels),
  leader lines, and semi-opaque backgrounds.
* **Cinematic camera:** keyframed, and a function of sim time, so it is deterministic. Slow wide orbit → dolly into the
  centroid of the stimulated neurons at stimulus onset → hold → pull back as activity spreads (spread time from the
  data: 60 % of the responding neurons reached) → keep orbiting. Mouse input takes over for 4 s; there are front, side
  and top presets.
* **UI:** play/pause, 0.1×–10× speed, scrubber, sliders, per-class visibility, colour schemes, double-click to identify
  a neuron.
* **HUD:** sim time, neurons active in the last 5 ms, stimulus state, MN9 last-spike time, fps, raster and PSTH.
* **Render mode** (`?render=1`): time and camera come only from the frame number (`window.__viz.renderFrame(n)`).
  Playwright screenshots every frame and ffmpeg encodes 1920×1080 at 60 fps.

## Data and how it was derived

| What | Source | Result |
|---|---|---|
| Neurons / connectivity | `Drosophila_brain_model/2023_03_23_completeness_630_final.csv`, `…connectivity_630_final.parquet` | 127,400 neurons, 14,687,178 pairs |
| Positions, classes, NT | FlyWire annotations at materialization 630 ([flywire_annotations@2ee6c7c](https://github.com/flyconnectome/flywire_annotations/tree/2ee6c7c75f90f661d3848869e762b4587427a798)) | **127,322 / 127,400 root IDs match directly (99.94 %)**; soma for 115,562, `pos` point for 11,758 |
| Unpositioned | — | 2 placed near same-class neurons, 78 unannotated placed at their synaptic-partner centroid (+3 µm jitter); flagged |
| FlyWire cell types (783) | flywire_annotations@a83b277, mapped to 630 via `supervoxel_id` | 126,112 / 127,400 neurons typed |
| Brain shell / neuropils | navis-flybrains 0.6.3 `FLYWIRE_whole_brain.ply`; fafbseg 3.2.3 `JFRC2NP.surf.fw` | `brain.glb` |
| Skeletons | FlyWire 630 precomputed skeletons (`flyem.mrc-lmb.cam.ac.uk/flyconnectome/flywire_skeletons_630`, the fafbseg source) | 40 neurons, 125,555 segments |
| Neuropil → neurons (live mode) | FlyWire 783 `per_neuron_neuropil_count_pre_783.feather` (Zenodo 10676866, md5-checked) | top 40 neurons by presynapses per neuropil |
| Shiu et al. groups | `Drosophila_brain_model/figures.ipynb`: `neu_JON_CE` (70), `neu_JON_F` (60), `neu_JON_D_m` (16), `id_DN1_1` (aDN1), `id_DN2_l` (aDN2), `id_aBN1` | used verbatim |

## Body and the brain → body decoder

**The decoder is a simplified approximation** (`embodied/body.py`). The model has no VNC, muscles or proprioception.
Firing rates of identified neurons are filtered (40–50 ms) and mapped onto body commands by hand-made rules; the full
list is in `embodied/decoder_neurons.md`.

| Channel | Neurons (630) | Body command |
|---|---|---|
| proboscis | MN9 720575940660219265 (FlyWire CB0701) | pitch of head–rostrum and rostrum–haustellum (flygym 2.x has proboscis joints; no substitution) |
| forward walk | DNp09 ×2 (= P9, Bidaye et al. 2020) | tripod-CPG amplitude (flygym_demo CPG + preprogrammed steps) |
| backward | MDN ×4 | reversed CPG |
| turning | DNa01 ×2, DNa02 ×2 (left − right) | left/right amplitude asymmetry |
| grooming | **aDN1 = DNg62, aDN2 = DNge078** (×2 each; root IDs from Shiu et al.'s notebook) | scripted foreleg antennal sweep (6 Hz) between two poses solved by **IK on the NeuroMechFly body** (`grooming_ik.py`) |

- **Not found (not guessed):** `oDN1` and `aDN3` have no FlyWire cell type.
- **Replaced stand-in:** the earlier DNg12 grooming stand-in stays at 0 Hz under JO input.
- **Naming conflicts:** hemibrain DNa01 is FlyWire DNae001, and hemibrain DNp09 is FlyWire DNp71. Both are reported,
  not used.

### Antennal grooming (Shiu et al. 2024 protocol)

Johnston's-organ neurons: the annotations list 1,105 JO neurons, 1,093 of them in the model. I used Shiu et al.'s
own 146 left-antenna JONs. Results from the validated LIF, 5 trials, mean Hz (`embodied/out/screen_jo.md`):

| | JON_all 220 Hz | JON_all 140 Hz | JON_CE 140 Hz | JON_F 140 Hz |
|---|---:|---:|---:|---:|
| aDN1 (DNg62) | 37.4 | 17.2 | 10.8 | 0.0 |
| aDN2 (DNge078) | 37.8 | 17.4 | 16.6 | 0.0 |
| aBN1 (SAD093) | 76.8 | 45.8 | 47.8 | 0.8 |

- JO-CE drives aBN1 and JO-F does not, which reproduces the paper's model and imaging result.
- The contralateral aDN1/aDN2 stay silent.
- 99 descending neurons reach ≥ 2 Hz in at least one condition.
- Body: in open loop, JO-driven aDN activity raises the forelegs into the antennal sweep.
- In the **dust closed loop**, a dust particle on the left arista gates JO input at 220 Hz. The foreleg tarsi wipe it
  once they have spent 250 ms within 0.2 mm of it (geometric contact). Then JO input stops and the aDNs fall silent.

### Brain-driven walking (`embodied/out/screen_walk.md`, `screen_lc.md`, 3 trials each)

- **Photoreceptors** (R1-6/R7/R8, up to all 3,419 at 50 Hz): **no descending neuron responds**.
  - Only 51 % of their output synapses are excitatory in the model; histamine isn't among the predicted transmitters.
  - The LIF is silent at rest, so it can't express the optic lobe's sign-inverting computations.
- **Odor (ORNs):** any glomerulus (vinegar set, CO2/V, geosmin/DA2, all left ORNs) gives the same near-saturating
  response: about 8,500 neurons, DNb05 near 200 Hz. **DNp09 and MDN stay at 0 Hz**; only DNa01/DNa02 fire. No walking.
- **Visual projection neurons:** DNp09's strongest inputs in the connectome are LC9, LC31a/b and LCe04.
  - Driving them recruits DNp09: left LC9 at 60 Hz → 35 Hz; left LC set at 80 Hz → 122 Hz; both sides → 116/93 Hz.
  - Steering DNs respond as well.
  - The brain also **suppresses MN9 while LC drive is high**: LC + sugar gives MN9 0 Hz, against 62 Hz for sugar
    alone.
- **`forage` closed loop (walking from real DN activity, no external drive):**
  - flygym's compound eyes (721 ommatidia per eye) count dark-object ommatidia per eye. That count drives the same-side
    LC9/LC31a/LC31b/LCe04 at up to 100 Hz.
  - **Assumption:** this mapping stands in for optic-lobe processing. It **adapts** (drive = coverage − baseline,
    τ 250 ms), so a growing image drives the LCs and a static one does not.
  - The fly walks to the dark syrup droplet (DNp09 up to about 130 Hz) and stops when the image stops growing.
  - Leg contact with the droplet then drives the sugar GRNs, and MN9 extends the proboscis (60–108 Hz). Feeding starts
    only once walking has stopped, because of the LC → MN9 suppression above.
- The older `sugar` closed-loop scenario uses an **external** walking drive, labelled so; `forage` supersedes it.

### Body camera

- A picture-in-picture close-up of head, antennae, forelegs and proboscis (front-left, where the left antenna is
  visible).
- A visible food droplet: amber in open loop, dark syrup in `forage` (so the eyes can see it).
- The tracking camera follows the fly as it walks.
- The HUD shows the decoder rows, the sensory gate and the input rates.

### NumPy LIF (closed loop and live mode)

- `embodied/lif.py` is an event-driven port of the Shiu model with the exact parameters and Brian2's per-step order:
  1. `not_refractory` check, then exact linear integration.
  2. Threshold.
  3. Delayed `g += w` and Poisson `v += 68.75 mV`.
  4. Reset.
- Brian2 writes `(unless refractory)` variables conditionally, so input arriving during the refractory period is
  discarded; the port does the same.
- Only "touched" neurons are updated. Untouched neurons sit exactly at rest (v = v₀, g = 0), which is a fixed point
  of the exact update, so this is bit-identical.
- **Checks** (`validate_lif.py` plus an identical-input test):
  - The same input spike times give **spike-for-spike identical output to Brian2** (13,355 of 13,355 spikes over 1 s).
  - Over 30 vs 30 independent sugar trials, Pearson r = 0.9998 on per-neuron rates (pre-set criterion ≥ 0.95), MN9
    84.6 vs 84.1 Hz.

## Real vs rewired

`compare.py` renders the persistence experiment for the real connectome and for rewired seed 1 (postsynaptic targets
shuffled; degrees and signs kept). Both get the same stimulus protocol and the same camera path, side by side. The
bottom bar overlays both PSTHs with a playhead and the **time to silence after stimulus off** (last spike of any neuron
− 500 ms):
- **real connectome: 35.2 ± 11.5 ms** (10 trials; rendered trial 0: 45.7 ms);
- **rewired: 4.9 ± 1.9 ms** (10 trials; trial 0: 5.3 ms).

The values are in `render/out/compare_real_vs_rewired.json`.

## Live mode (live.html + live/server.py)

```bash
.venv/bin/python viz/live/server.py            # ws://localhost:8787 (8765 is taken on this machine)
cd viz/web && npm run dev                      # http://localhost:5173/live.html
```

- The server runs the NumPy LIF and streams spikes in 10 ms chunks of 1 ms frames.
- **Click a label** to stimulate that group (150 Hz, 500 ms).
- **Shift+click a neuropil** to stimulate the 40 neurons with the most presynapses in it.
- **Double-click a neuron** to open the inspector: FlyWire type, class, transmitter, top 10 input and output partners
  with signed synapse counts, a live 1 s spike train, and a "stimulate this neuron" button.
- **Achievable speed on this machine** (2 ARM cores, no GPU, idle CPU, uncapped):
  - **0.18× real time** with the sugar circuit active (about 14k neurons touched);
  - **7.3×** for a silent brain right after reset.
- The "touched" set only shrinks on **reset**, which is what keeps the update exact. After a stimulus, speed stays near
  0.18× until you reset. A 1× speed cap is the default.

## Performance (measured here, software WebGL)

The 60 fps target cannot be verified on this server: it has no GPU, so headless Chromium renders WebGL with Mesa
llvmpipe on 2 cores.
`render/bench.mjs` times synchronous frames (activity update, scene, bloom, labels) on an idle CPU:

| Setting (llvmpipe, sugar trial) | ms / frame | fps | without bloom |
|---|---:|---:|---:|
| 1600×900, all layers (points, 60k edges, 40 arbors, shell, labels, bloom) | 307 | 3.3 | 185 ms |
| 1920×1080, all layers | 368 | 2.7 | 198 ms |
| 1600×900, morphology off | 258 | 3.9 | 134 ms |

- Edges with nothing to draw are culled in the vertex shader. That made default frames 2.3× faster, and 5× with all
  200k edges.
- A desktop GPU draws this as a handful of draw calls.
- If 60 fps is missed: lower edges, bloom, or morphology.
- Offline renders take about 0.7–1.5 s per frame including PNG capture. `render_all.sh` takes about 1–1.5 h.

## Limitations

* Positions are somata (or one annotated point). Morphology is drawn for 40 neurons only.
* Edges show 200k of 14.7M pairs. Pulses use these edges only.
* Activity comes from the Shiu et al. LIF model: point neurons, uniform 1.8 ms delay, synapse count × sign, no
  neuromodulation and no spontaneous activity. That is why photoreceptor and odor input do not produce specific
  behaviour (see above).
* The decoders and sensory encodings are hand-made approximations, stated above:
  - grooming poses come from IK (legs may pass through the head mesh, because leg–head collision isn't modelled);
  - the eye → LC mapping (with adaptation) stands in for the optic lobe;
  - leg contact stands in for the labellar GRNs;
  - dust contact is geometric.
* Nothing outside the decoders moves the body. Wings, abdomen, head and antennae are rigid or passive.

## Sources / citations

* FlyWire connectome: Dorkenwald et al. 2024, *Nature* 634:124. Annotations: Schlegel et al. 2024, *Nature* 634:139.
  Data CC-BY 4.0.
* Whole-brain LIF model: Shiu et al. 2024, *Nature* 634:210 (github.com/philshiu/Drosophila_brain_model). The JO lists
  and the aDN1/aDN2/aBN1 IDs come from its `figures.ipynb`.
* NeuroMechFly v2 / FlyGym: Wang-Chen et al. 2024, *Nature Methods* 21:2353 (flygym 2.1.1, Apache-2.0; flygym_demo
  CPG).
* Meshes and skeletons: navis-flybrains (Bates et al. 2020, *eLife* 9:e53350); fafbseg (FlyWire precomputed skeletons);
  JFRC2 neuropils (Ito et al. 2014).
* Cell types: Bidaye et al. 2014 (MDN), Bidaye et al. 2020 (P9/DNp09), Rayshubskiy et al. 2020 (DNa01/DNa02),
  Hampel et al. 2015 (aDN), Guo et al. 2022 (DNg12).
