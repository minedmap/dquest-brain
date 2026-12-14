# exhibit — "초파리 뇌를 깨워 보세요" (interactive exhibition page)

A touch-screen exhibition page that runs the whole-brain LIF model (Shiu et al. 2024, FlyWire 630, 127,400 neurons,
14,687,178 connected pairs) **in the visitor's browser**. Nothing is pre-recorded: every spike is computed live on the
real connectome. UI text is Korean.

| File | What it is |
|---|---|
| `index.html` | The page: WebGL2 point cloud of all neurons (soma positions), six experiments, live counters, spike histogram, a 2D fly whose proboscis, foreleg and antenna follow the decoder neurons |
| `sim-worker.js` | The model, in a Web Worker: a JavaScript port of `viz/embodied/lif.py` (`ShiuLIF`), plus the connectome decoder. Also loads in Node (`require`) |
| `build_data.py` | Builds `data/` from the submodule's connectome and the viewer assets |
| `check_lif.js` | Runs the same JavaScript model in Node and prints the numbers `verify/` records |
| `data/` | Generated (git-ignored), about 41 MB |

## Experiments

1. **Sugar** — 21 sugar GRNs at 150 Hz, 0–1000 ms → MN9 fires, proboscis extends (H1).
2. **Bitter** — 21 bitter GRNs at 150 Hz → spread stays local, MN9 silent (H2).
3. **Sugar × bitter** — visitor sets both rates (0–200 Hz, steps of 50, the H3 grid); a history of MN9 rates builds up.
4. **Antenna** — 146 left JO neurons (Shiu et al. JON_CE + JON_F + JON_D_m) at 220 Hz → aDN1/aDN2 → foreleg grooming.
5. **After the stimulus** — sugar 200 Hz for 500 ms, then off; real vs degree-preserving rewired connectome (H4).
6. **Free touch** — tapping the brain drives the 40 neurons nearest the touched point at 200 Hz for 400 ms.

Kiosk behaviour: large touch targets, no keyboard needed, a "처음으로" (home) button, speed 0.1× / 0.25× / 1×, and an
attract loop (sugar → antenna → bitter) after 2 minutes without input.

## Faithfulness

- Same parameters, same per-step order (groups → thresholds → synapses → resets), exact linear integration, input to
  refractory neurons dropped, 1.8 ms delay, Poisson targets with `rfc = 0` — as in `viz/embodied/lif.py`.
- Only the random numbers differ (Poisson draws use a JavaScript PRNG), so runs match the NumPy/Brian2 model
  statistically, not spike for spike.
- The rewired control uses the `persist_sim.py` rule (permute the postsynaptic column over all rows: every in- and
  out-degree and every presynaptic weight and sign kept), with its own RNG, so it is not numpy's seed 1.
- The fly drawing is a simplified version of the decoder in `viz/embodied/body.py` (exponentially filtered rates of MN9,
  aDN1/aDN2, DNa01/02); there is no NeuroMechFly physics in the browser.

Checked in Node against the repo's records (`check_lif.js`; numpy LIF run alongside for the correlations):

| | This port | Repo record |
|---|---|---|
| Sugar 150 Hz, MN9 | 83–88 Hz | 83.6 ± 4.7 Hz |
| Per-neuron rates vs NumPy LIF (sugar / bitter) | r = 0.999 / 0.998 | — |
| Persistence after sugar off, real / rewired | 34–59 ms / 0–9 ms | 35.2 / 5.7 ms |
| JO 220 Hz, aDN1 / aDN2 (stimulated side) | 39 / 39 Hz | 37.4 / 37.8 Hz |

## Build and run

```bash
.venv/bin/python viz/prepare_assets.py        # neuron positions and classes -> viz/web/public/data/
.venv/bin/python exhibit/build_data.py        # -> exhibit/data/ (~41 MB)
node --max-old-space-size=4000 exhibit/check_lif.js sugar 5    # optional: sugar | bitter | persist | rewired | jo
cd exhibit && python3 -m http.server 8000     # open http://localhost:8000/
```

The page needs WebGL2, `DecompressionStream` (current Chrome, Edge, Safari, Firefox) and about 300 MB of memory for the
worker. The connectome is about 41 MB on first load. Simulation speed depends on the CPU: sugar runs at about real
time on one core, the antenna experiment at about a third of real time; the page slows the clock instead of dropping
steps.
