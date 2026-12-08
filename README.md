# dquest-brain

Simulation experiments on the whole-brain *Drosophila* connectome LIF model
([philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model), included as a git submodule),
plus cross-species comparisons (larva, worm).

## Layout
- `exp01_sugar.py`, `persist_sim.py`, `species_sim.py` — simulations
- `analyze_exp02.py`, `report_exp0*.py` — analysis and report generation
- `colab_*.sh` / `colab_*worker.py` — batch dispatch of runs to Colab VMs
- `report/` — generated HTML/PDF reports and figures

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

### Running on Colab (optional)
`colab_*.sh` dispatch runs to Google Colab VMs. Each worker clones the model and installs `brian2` on the VM by itself.
They need a `colab-acct` command-line tool on your `PATH` (or at `~/.local/bin/colab-acct`), which is **not** included
in this repository; without it, run the simulations locally as shown above.
