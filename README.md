# dquest-brain

Simulation experiments on the whole-brain *Drosophila* connectome LIF model
([philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model), included as a git submodule;
FlyWire snapshot 630, 127,400 neurons), plus cross-species comparisons (larva, worm), a 3D viewer with an embodied
NeuroMechFly body, and an automated, pre-registered verification of the five experiment hypotheses.

![3D connectome viewer: sugar GRN stimulation, MN9 firing](viewer.png)

*The viewer (`viz/`) replaying trial 0 of the sugar experiment: every neuron is a point at its soma, spikes flash,
key circuit neurons are labelled; raster and PSTH at the bottom left.*

## Results at a glance

Five hypotheses were tested in October (`report/exp0*_report.html`) and re-run automatically on the viz stack by
`verify/`, with criteria locked before any run (full run `20261209-174847-full`, report and clips in the
[verify-v1 release](https://github.com/minedmap/dquest-brain/releases/tag/verify-v1)).

| | Hypothesis | October | verify-v1 | Key numbers (verify-v1) |
|---|---|---|---|---|
| H1 | Sugar GRNs → MN9 (feeding motor neuron) fires | supported | supported | MN9 83.6 ± 4.7 Hz in 30/30 trials, r = 0.995 vs Shiu et al. |
| H2 | Bitter input spreads beyond the short motor path | not supported | not supported | 62 vs 422 responding neurons, ≤ 2 hops, MN9 0 Hz |
| H2b | Bitter-responding neurons reach integrative neuropils (new) | — | supported | 12/62 (19 %) have an MB/LH/SMP/SLP/SCL… main neuropil |
| H3 | Sugar × bitter: graded tradeoff, not a sum | supported | supported | tradeoff −45.6 Hz (95 % CI −46.6 to −44.6) |
| H3-PER | Virtual proboscis extension follows the tradeoff (new) | — | supported | pipeline consistency only (the decoder follows MN9) |
| H4 | Activity outlasts the stimulus longer than in rewired controls | supported | supported | persistence ratio 7.4, residual ratio 4.0, p ≈ 1e-7, 10 seeds |
| H5 | Worm < larva < adult (reach, persistence) | partially | partially | persistence and residual orderings hold, reach does not |

Model results show structural support from the wiring, not evidence of experience or consciousness.

## Layout
- `exp01_sugar.py`, `persist_sim.py`, `species_sim.py` — simulations (Brian2)
- `analyze_exp02.py`, `report_exp0*.py` — analysis and report generation
- `gpu_sim.py` — runs experiments on your own NVIDIA GPU (brian2cuda)
- `run_adult_u_trials.sh`, `watchdog.sh`, `memguard.sh` — local trial runner and memory guards
- `report/` — October HTML/PDF reports and figures
- `viz/` — 3D connectome viewer, embodied NeuroMechFly body, NumPy LIF, video renders (see `viz/README.md`;
  videos in the [viz-v1 release](https://github.com/minedmap/dquest-brain/releases/tag/viz-v1))
- `verify/` — automated re-run of the pre-registered hypotheses: specs in `verify/hypotheses/`, lock in
  `verify/prereg.lock`, deviations in `verify/DEVIATIONS.md`; outputs in `verify/out/<run_id>/` (git-ignored)
- `Drosophila_brain_model/` — submodule: model code and FlyWire connectome files
- `.claude/commands/verify.md` — `/verify` command for Claude Code

## Setup

### 1. Requirements
- Linux (tested on linux-arm64, 2 cores, 11 GB RAM, no GPU) or macOS (video rendering, see [macOS](#macos))
- Python 3.14 for the simulations and analysis; Python 3.12 for the NeuroMechFly body (`viz/`, `verify/`)
- Git, and the [GitHub CLI](https://cli.github.com/) `gh` for downloading the data release
- For `viz/` and `verify/`: Node 22 and ffmpeg (tested with 6.1)
- Korean fonts for report figures and HTML (Noto Sans CJK KR, e.g. `sudo apt install fonts-noto-cjk`);
  without them, Korean labels render as boxes
- Enough RAM for the full-brain simulation. `watchdog.sh` kills Brian2 runs when available memory drops below 2 GB;
  `verify/` stops cleanly at the same limit and runs in about 6 GB.

### 2. Clone
The scripts use hardcoded paths under `~/dquest-brain`, so clone into your home directory with that name:
```bash
cd ~
git clone --recurse-submodules https://github.com/minedmap/dquest-brain.git
cd dquest-brain
```
If you cloned without `--recurse-submodules`, run `git submodule update --init`.
The submodule brings in the model code (`model.py`, `utils.py`) and the FlyWire connectome files (~190 MB).

### 3. Python environment
```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
# only for viz/ and verify/:
.venv/bin/pip install -r viz/requirements.txt -r verify/requirements.txt
```
The viewer, renderer and body need more setup (npm packages, Playwright, the Python 3.12 `.venv-fly` with flygym):
see [viz/README.md → Setup](viz/README.md#setup).

### 4. Data
`results/` and `species/` (simulation outputs and connectome datasets) are not tracked in git. Download them from the
[data-v1 release](https://github.com/minedmap/dquest-brain/releases/tag/data-v1) and unzip in the repo root:
```bash
gh release download data-v1 && unzip results.zip && unzip species.zip
```
To run simulations from scratch instead, create the output folder: `mkdir -p results`.
`species/larva/Supplementary-Data-S1` is supplementary data from a third-party publication and remains under its original authors' terms.
The worm connectome (Cook et al. 2019) ships with the `cect` package.
`verify/` needs `results/` (it checks its metric code against the October results) and downloads the FlyWire 783
per-neuron neuropil tables (Zenodo 10676866, ~250 MB, md5-checked) on first use.

## Running

### Experiments (October)

| Script | What it does | How to run |
|---|---|---|
| `exp01_sugar.py` | Sugar-neuron stimulation, writes `results/sugar_n<N>.parquet` | `cd Drosophila_brain_model && ../.venv/bin/python ../exp01_sugar.py <n_run> <n_proc>` |
| `persist_sim.py` | Stimulus ON/OFF persistence experiment, real or rewired connectome | `.venv/bin/python persist_sim.py <exp_name> <rewire_seed (0=real)> <n_run> <rate_hz> <t_on_ms> <t_total_ms> <ids_comma> [n_proc] [unsigned]` |
| `run_adult_u_trials.sh` | 10 local trials of `persist_sim.py` (unsigned adult connectome) | `./run_adult_u_trials.sh` |
| `species_sim.py` | Same LIF protocol on worm and larva connectomes, writes `results/species/` | `.venv/bin/python species_sim.py` |
| `report_exp01.py` … `report_exp05.py` | Build figures and HTML reports in `report/` from `results/` | `.venv/bin/python report_exp0N.py` |
| `watchdog.sh`, `memguard.sh` | Kill simulations when available memory drops below 2 GB; log to `results/memguard.log` | `./watchdog.sh &` |

### Viewer, embodied fly and videos
See [viz/README.md](viz/README.md): asset preparation, the viewer (`cd viz/web && npm run dev`), live mode, open- and
closed-loop body runs, and `viz/render/render_all.sh` for all videos.

### Verification (`verify/`)
Re-runs H1–H5 (plus H2b and H3-PER) on the NumPy LIF, which is spike-identical to Brian2 for identical inputs,
the NeuroMechFly body and the 3D viewer, and judges each hypothesis only by the criteria locked in
`verify/prereg.lock`.

```bash
# prerequisites: data-v1 unzipped, viz setup done, viewer assets built once
.venv/bin/python viz/prepare_assets.py && .venv/bin/python viz/fetch_skeletons.py

.venv/bin/python -m verify run H1 --tier smoke            # ~5 min: 3 trials per condition, verdict + clip
.venv/bin/python -m verify run all --tier full            # ~2 h on 2 cores: trial counts from the specs
.venv/bin/python -m verify report <run_id>                # Korean report.html + report.pdf
```
In Claude Code: `/verify <H1..H5|H2b|H3-PER|all> [smoke|full]`.

- Gates run first and stop the run on failure. They check the prereg hashes, the data md5s, and the metric code
  (which must reproduce the October summaries exactly, 86 checks). They compare Brian2 and the NumPy LIF spike for
  spike on identical inputs, check that there is no activity without a stimulus and that inputs fire at their Poisson
  rate, check that rewired connectomes keep every degree and sign, and record the environment.
- Each run writes `verify/out/<run_id>/`: `manifest.json`, `raw/` (spike and joint-angle parquets), `metrics.json`,
  `verdicts.json`, `figures/`, `clips/` (1280×720, 30 fps, 150 ms no-input baseline), `keyframes/`, `report.html` and
  `report.pdf`.
- Every clip is checked automatically: it must not be blank or frozen, the viewer state must equal the values
  computed from the spike data on every frame, and brightness around the stimulated neurons must rise during the
  stimulus. Behaviour is read from logged joint angles, never from pixels.
- A verdict is SUPPORTED, NOT SUPPORTED, INCONCLUSIVE or (H5) PARTIALLY SUPPORTED. Reproduction against October is
  CONSISTENT or CHANGED, with every metric outside tolerance listed. If a full-tier verdict differs from October, the
  run marks it NEEDS HUMAN REVIEW and stops; old reports are never edited.
- Simulations are cached by condition, code and data hash, so runs are resumable.
- Criteria are never changed after seeing results; any change to a locked file is recorded in `verify/DEVIATIONS.md`.

### Running on your GPU (optional)
`gpu_sim.py` runs the same experiments on a local NVIDIA GPU with [brian2cuda](https://github.com/brian-team/brian2cuda).
It compiles the network once and then reruns the compiled program for each trial.

Extra requirements: an NVIDIA GPU, the CUDA toolkit (`nvcc` on `PATH`) and a C++ compiler.
brian2cuda pins `brian2==2.10.1`, so use a separate environment:
```bash
python3.14 -m venv .venv-gpu
.venv-gpu/bin/pip install -r requirements-gpu.txt
```

Examples (`SUGAR` = comma-separated FlyWire IDs, e.g. the `sugar=[...]` list in `exp01_sugar.py`):
```bash
SUGAR=$(grep -oE '7205759[0-9]+' exp01_sugar.py | head -21 | paste -sd,)

# constant stimulus for 1 s, 30 trials (like model.run_exp)
.venv-gpu/bin/python gpu_sim.py sugar_gpu --ids1 $SUGAR --rate1 150 --n-run 30

# persistence: stimulus on for 500 ms, record until 1000 ms, rewired connectome
.venv-gpu/bin/python gpu_sim.py persist_rw1 --ids1 $SUGAR --rate1 200 --t-on 500 --t-total 1000 --rewire-seed 1 --n-run 10
```
Options: `--ids2/--rate2` (second input group), `--unsigned` (all synapses excitatory), `--out` (default `results/`).
Results go to `results/<exp_name>.parquet` in the same format as the CPU scripts; build files go to `build/` (git-ignored).
Without a GPU, add `--device cpp` to run the same code on the CPU.

### macOS
Video rendering works on macOS with three platform switches:
- MuJoCo uses `MUJOCO_GL=cgl`.
- Headless Chromium uses ANGLE on Metal.
- Captions use matplotlib's bundled DejaVu fonts.

Homebrew's default ffmpeg lacks the `drawtext` filter used for captions, so install `ffmpeg-full`
(`brew install ffmpeg-full`). `viz/render/split.py` picks it up from `/opt/homebrew/opt/ffmpeg-full/bin` automatically.
