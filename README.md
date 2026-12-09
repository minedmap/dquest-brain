# dquest-brain

Simulation experiments on the whole-brain *Drosophila* connectome LIF model
([philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model), included as a git submodule),
plus cross-species comparisons (larva, worm).

## Layout
- `exp01_sugar.py`, `persist_sim.py`, `species_sim.py` — simulations
- `analyze_exp02.py`, `report_exp0*.py` — analysis and report generation
- `gpu_sim.py` — runs experiments on your own NVIDIA GPU (brian2cuda)
- `report/` — generated HTML/PDF reports and figures
- `viz/` — 3D connectome viewer, embodied NeuroMechFly body, video renders (see `viz/README.md`;
  videos in the [viz-v1 release](https://github.com/minedmap/dquest-brain/releases/tag/viz-v1))
- `verify/` — automated re-run of the pre-registered hypotheses (exp01–exp05) on the viz stack, with criteria
  locked in `verify/prereg.lock`: `python -m verify run all --tier full && python -m verify report <run_id>`
  (or `/verify` in Claude Code); report and clips in the
  [verify-v1 release](https://github.com/minedmap/dquest-brain/releases/tag/verify-v1)

## Setup

### 1. Requirements
- Linux, Python 3.14 (tested with 3.14.9 on linux-arm64)
- Git, and the [GitHub CLI](https://cli.github.com/) `gh` for downloading the data release
- Korean fonts for report figures and HTML (Noto Sans CJK KR, e.g. `sudo apt install fonts-noto-cjk`);
  without them, Korean labels render as boxes
- Enough RAM for the full-brain Brian2 simulation; `watchdog.sh` kills simulations when available memory drops below 2 GB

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
```

### 4. Data
`results/` and `species/` (simulation outputs and connectome datasets) are not tracked in git. Download them from the
[data-v1 release](https://github.com/minedmap/dquest-brain/releases/tag/data-v1) and unzip in the repo root:
```bash
gh release download data-v1 && unzip results.zip && unzip species.zip
```
To run simulations from scratch instead, create the output folder: `mkdir -p results`.
`species/larva/Supplementary-Data-S1` is supplementary data from a third-party publication and remains under its original authors' terms.
The worm connectome (Cook et al. 2019) ships with the `cect` package.

## Running

| Script | What it does | How to run |
|---|---|---|
| `exp01_sugar.py` | Sugar-neuron stimulation, writes `results/sugar_n<N>.parquet` | `cd Drosophila_brain_model && ../.venv/bin/python ../exp01_sugar.py <n_run> <n_proc>` |
| `persist_sim.py` | Stimulus ON/OFF persistence experiment, real or rewired connectome | `.venv/bin/python persist_sim.py <exp_name> <rewire_seed (0=real)> <n_run> <rate_hz> <t_on_ms> <t_total_ms> <ids_comma> [n_proc] [unsigned]` |
| `run_adult_u_trials.sh` | 10 local trials of `persist_sim.py` (unsigned adult connectome) | `./run_adult_u_trials.sh` |
| `species_sim.py` | Same LIF protocol on worm and larva connectomes, writes `results/species/` | `.venv/bin/python species_sim.py` |
| `report_exp01.py` … `report_exp05.py` | Build figures and HTML reports in `report/` from `results/` | `.venv/bin/python report_exp0N.py` |
| `watchdog.sh`, `memguard.sh` | Kill simulations when available memory drops below 2 GB; log to `results/memguard.log` | `./watchdog.sh &` |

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
