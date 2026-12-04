# A spiking spectrogram in NEST

Code and calibrated networks of the paper. A small network of leaky integrate-and-fire neurons, with
no external filter bank, splits a 1-D signal sampled at 1 kHz into four frequency bands
(0–5, 5–20, 20–80, 80–500 Hz). For every 1 s window, each band's output population fires in
proportion to the fraction *p* of the window's power that lies in the band: the four output
populations' spike trains are a spiking spectrogram.

With this repository you can:

- run one of the ten calibrated networks on your own recording and get the spike trains of all its
  groups, as numbers and as a raster plot;
- calibrate a network yourself, on the synthetic signals of the paper and, optionally, on your own
  data.

## Contents

```
networks/              the ten calibrated networks: order1_draw0.json … order1_draw9.json
src/
  inference.py         run a network on a recording (command line and Python API)
  simulate.py          calibrate or evaluate a network (command line)
  order1/params.yaml   the parameters the calibration starts from
  configs/bands.yaml   the band edges
  signals/             reading recordings; the synthetic signals of the calibration
  core/                the model in NEST, the calibration, helpers
environment.yml        the software environment
```

## Installation

```bash
conda env create -f environment.yml
conda activate spiking-spectrogram
```

Run every command from the repository root. NEST runs on CPU threads; no GPU is needed.

## Running a network on a recording

```bash
python -m src.inference recording.edf --channel Fpz-Cz        # draw 0, the default
python -m src.inference ecg.csv --channel lead_II --fs 360 --t0 60 --t1 120
python -m src.inference emg.npy --fs 2000 --draw 3 --out my_results/
python -m src.inference --demo                                # tones, mixtures and noise
```

**Input.** One channel of one file; `--t0` / `--t1` select a segment in seconds.

| format | sampling rate | channel |
|---|---|---|
| `.edf` (EDF / EDF+) | from the header | label or index |
| `.hea` / `.dat` (WFDB) | from the header | name or index |
| `.wav` | from the file | index |
| `.csv`, `.txt`, `.tsv` (numeric columns, optional header line) | `--fs` | column name or index |
| `.npy` (1-D, or 2-D samples × channels) | `--fs` | index |
| `.npz` (one array per channel) | `--fs` | array name or index |

The recording is resampled to 1 kHz and cut into non-overlapping 1 s windows (a trailing partial
window is dropped). Each window is z-scored and simulated on its own, so consecutive windows are
independent; it is preceded by its mirror image (1 s, discarded) so that the slowest detector starts
in steady state.

**The groups**, from low to high frequency; the four band outputs, in bold, form the spectrogram:

| group | neurons | role |
|---|---|---|
| `LP5` | 32 | low-pass at 5 Hz: **output of the band 0–5 Hz**; inhibits `BP5-20` |
| `BP5-20` | 10 | band-pass (band detector): **output of the band 5–20 Hz**; excited by `LP20`, inhibited by `LP5` |
| `LP20` | 32 | low-pass at 20 Hz: excites `BP5-20`, inhibits `BP20-80` |
| `BP20-80` | 10 | band-pass: **output of the band 20–80 Hz**; excited by `LP80`, inhibited by `LP20` |
| `LP80` | 32 | low-pass at 80 Hz: excites `BP20-80`, inhibits `BP80-500` |
| `BP80-500` | 10 | band-pass: **output of the band 80–500 Hz**; excited by `LP500`, inhibited by `LP80` |
| `LP500` | 10 | all-pass (low-pass at the 500 Hz upper edge): excites `BP80-500` |

The decoded power fraction of band *k* in a window is p̂ = clip(a·count + b, 0, 1), where count is
the number of spikes of the band's output group in the window.

**Output**, in `results/<recording>/` or `--out`:

| file | content |
|---|---|
| `<name>_spikes.npz` | for each group `G`: `G_t` (spike times in s from the start of the file), `G_neuron`, `G_window`, `G_tau_ms` (membrane τ of each neuron); per window: `window_start`, `group_counts`, `p_hat`, `p`; the names of the groups and bands, the source file and the network |
| `<name>_spikes.csv` | one row per spike: `group, neuron, window, t_s` |
| `<name>_windows.csv` | one row per window: start time, decoded (`p_hat_*`) and true (`p_*`, FFT) power fraction of each band, spike count of each group (`count_*`) |
| `<name>_raster.png` | the input and the raster of every group, band outputs in colour; the first `--plot_s` seconds (default 30) |

**Python:**

```python
from src.inference import load_network, process, save, raster_plot

net = load_network(draw=0)
res = process(net, "recording.edf", channel="Fpz-Cz")     # res["groups"]["LP5"]["t"], …; res["p_hat"]
save(res, "out/", "recording")
raster_plot(res, "out/recording_raster.png", seconds=60)

out = net.run(X, spikes=True)       # your own windows X [N, 1000] at 1 kHz; out["spikes"][group]
```

**Cost and reproducibility.** A window takes a few tens of milliseconds at 16 threads; a batch of up
to 300 windows takes about 3 GB of memory. Spike trains are reproduced exactly at the number of NEST
threads of the calibration, 16, which is the default; with another `--threads` they are
statistically equivalent but not identical.

## The networks

`networks/order1_draw{d}.json` is draw *d* of the network: each draw redraws every random quantity
(τ_m spreads, gain mismatch, the detectors' time constants, the noise seeds). The network has 136
neurons, NEST `iaf_psc_exp` integrated at 0.1 ms; the input is held at 1 kHz as a step current. A
network file is all that is needed to rebuild the network:

| part | in the network file |
|---|---|
| `LP5`, `LP20`, `LP80`: rectifying low-pass groups | `groups.<boundary>`: fitted design frequency `f`, spreads, seeds |
| `LP500` | `groups_ap.AP` |
| `BP5-20`, `BP20-80`, `BP80-500`: LIF band detectors, τ_det = 2 / lower band edge | `bands[k]`: `exc`, `inh`, selected weights `w_exc`, `w_inh`, `tau_det` |
| read-out of each band | `bands[k]`: `decode_a`, `decode_b` |
| the parameters of the calibration | `params` |

## Calibrating a network

```bash
python -m src.simulate calibrate --seed 0          # → results/order1/run_s0/calibrated.json
```

The calibration has four steps:

1. it fits the design frequency of each low-pass group, so that the group's half-increment cutoff
   falls on its band boundary;
2. it checks the groups on tones;
3. it simulates the band detectors over a grid of excitatory / inhibitory weights on the calibration
   windows;
4. for each band, it selects the weight point with the lowest error of the linear read-out, within a
   leak bound on tones and a rate bound, and fits the read-out.

Then the network is evaluated on held-out windows. `--seed d` sets every random quantity: with the
default parameters (`src/order1/params.yaml`) and 16 threads it repeats the calibration of
`networks/order1_draw{d}.json`. The result runs like a published network:
`python -m src.inference REC --network results/order1/run_s0/calibrated.json`.

**Your own data.** By default the calibration and the evaluation use synthetic signals: tones, random
spectral mixtures, coloured noise, and simulated ECG, EMG and EEG (`src/signals/synthetic.py`). To
add your own data, cut a recording into 1 s windows (`--save_windows`) and add them as a family with
its weight in the objective:

```bash
python -m src.inference my_train.edf --channel C3 --save_windows my_train.npy
python -m src.simulate calibrate --seed 0 \
    --set calibration.families.mine=1 --set calibration.files.mine=my_train.npy
```

Other families can be weighted down or out, e.g. `--set calibration.families.mix=0`; keep `tones`,
which the leak bound of step 4 uses. Two more modes:

```bash
# your test windows in the evaluation, also of a published network
python -m src.simulate evaluate --calibrated networks/order1_draw0.json --out DIR \
    --set evaluation.families.mytest=1 --set evaluation.files.mytest=my_test.npy
# step 4 again on a run's saved counts, with other selection settings, without simulating
python -m src.simulate reselect --calibrated RUN/calibrated.json --set calibration.leak_oct=1 --out DIR
```

**Cost.** A calibration takes about 55 min at 16 threads and about 110 GB of memory (step 3 holds the
whole weight grid for 300 windows per NEST kernel). `--set calibration.chunk=100` lowers the memory
to about 40 GB, but changes the kernels' random streams, so the result no longer repeats the
published draw exactly.

## Citation

The reference of the paper will be added on publication.
