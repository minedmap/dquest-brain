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
```bash
git clone --recurse-submodules https://github.com/minedmap/dquest-brain.git
```
`results/` and `species/` (simulation outputs and downloaded datasets) are not tracked; rerun the scripts to regenerate them.
