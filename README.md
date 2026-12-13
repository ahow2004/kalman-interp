<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="kalmanterp" src="assets/logo-light.svg" width="560">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/kalmanterp/"><img alt="PyPI" src="https://img.shields.io/pypi/v/kalmanterp"></a>
  <a href="https://huggingface.co/ahow2004/kalmanterp-zoo"><img alt="Model zoo" src="https://img.shields.io/badge/%F0%9F%A4%97%20model%20zoo-kalmanterp--zoo-blue"></a>
  <a href="https://github.com/ahow2004/kalman-interp/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/ahow2004/kalman-interp/actions/workflows/tests.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p align="center"><img alt="kalmanterp in the terminal" src="assets/demo.gif" width="760"></p>

## About

kalmanterp is a ground-truth benchmark for interpretability tools. It trains small transformers to track a moving target from noisy measurements, a problem where the Kalman filter gives the exact Bayes-optimal answer. At every timestep you know the true state estimate, its covariance and the Kalman gain, so you can check whether a probe, a patching result or a feature dictionary finds what is actually there.

Measurements drop out at random, and measurement and process noise are drawn fresh for every episode. The filter's covariance and gain therefore depend on the data, so a probe has to read them from the model rather than from the timestep. The model gets no noise parameters and infers them in context.

The package includes training with full ground truth, a trained model zoo on Hugging Face, and scoring for linear and MLP probes, head patching, distributed alignment search (DAS), sparse autoencoders, attribution-patching circuits and steering vectors. Planned work is in [ROADMAP.md](ROADMAP.md).

## Installation

```bash
pip install "kalmanterp[all]"
```

Plain `pip install kalmanterp` covers training, the model zoo and probe scoring. The `[all]` extra adds the libraries behind the other tools: pyvene for DAS, SAELens for sparse autoencoders and matplotlib for figures. Each is also available on its own as `kalmanterp[das]`, `kalmanterp[sae]` or `kalmanterp[plots]`.

Match the PyTorch build to your GPU driver. On a CUDA 12.8 driver, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

## Quick Start

Everything runs through one command:

```bash
kalmanterp                                # commands and version
kalmanterp zoo                            # the model zoo and each model's gap to optimal
kalmanterp eval --method linear_probe     # score a probe on every model in the zoo
```

Each subcommand is also installed on its own as `kalmanterp-eval`, `kalmanterp-train` and `kalmanterp-analyze`. Set `NO_COLOR=1` for plain output.

The zoo downloads from [ahow2004/kalmanterp-zoo](https://huggingface.co/ahow2004/kalmanterp-zoo) the first time. Each line of the report gives the probe's held-out R² against the Kalman ground truth, the same probe's R² on an untrained model of the same architecture, and the lift between the two.

Score your own method:

```python
import kalmanterp as kt

class MyMethod(kt.Method):
    name = "my_method"
    def fit(self, model, data):          # optional: fit on half of the shared eval set
        ...
    def readout(self, model, data):      # return {target: tensor (n, T, k)}
        ...

report = kt.evaluate(MyMethod(), kt.load_zoo())
print(report.summary())
```

or from the command line:

```bash
kalmanterp eval --method my_method.py:MyMethod --out report.json
```

Readout targets are `state_xh` (the Kalman state estimate), `log_cov_diag` (log of the covariance diagonal) and `gain_K` (the four Kalman gains). A method can report any subset. Gains are scored only on steps where a measurement arrived, and the first four steps of each episode are left out because the prior dominates there.

## Scored Tools

Each analysis runs on every model in the zoo and on untrained controls:

```bash
kalmanterp eval --method mlp_probe          # nonlinear probe, early-stopped
kalmanterp eval --analysis patching         # per-head patching on a measurement gap
kalmanterp eval --analysis das              # distributed alignment search (pyvene)
kalmanterp eval --analysis das --das_coast --das_window 1 4 8   # multi-step scoring
kalmanterp eval --analysis sae              # TopK or L1 sparse autoencoders (SAELens)
kalmanterp eval --analysis circuits         # attribution patching and head-circuit faithfulness
kalmanterp eval --analysis steering         # difference-of-means velocity steering
```

What makes the scoring exact is that the Kalman state is a sufficient statistic. Patching or steering a model has a known right answer: the filter run on the counterfactual input, or the filter with its velocity estimate shifted by the steering amount. Each tool is scored against that answer instead of against the model's own behavior.

- Head patching drops three measurements, patches each attention head from the corrupted run into the clean one, and compares each model's shift in prediction with the Bayes-optimal filter's shift.
- DAS learns a low-rank subspace at one timestep and layer, swaps it between two episodes with the same noise levels, and scores how close the patched prediction comes to the filter run on the spliced measurements. Controls are an untrained rotation, the full residual swap and untrained models. Coast mode (`--das_coast`) removes the measurements after the swap, so the filter's answer depends on position and velocity separately, and `--das_window` swaps the subspace over several recent positions.
- SAEs report reconstruction R², L0 and dead features first, then how well single features and the best eight features recover each Kalman variable.
- Circuits rank heads by attribution patching and by exact patching, then keep the top k heads, mean-ablate the rest and score whether the gap response survives.
- Steering adds a velocity direction to the residual stream and checks the size and shape of the response against the filter's exact response to the same velocity shift, with a random-direction control.

## Results So Far

`python scripts/run_tools.py` reproduces every number here. All results are on the six-model zoo.

- Probes read the state estimate almost perfectly (R² 0.96–0.99) and recover about half of the covariance and gain (0.34–0.64). An early-stopped MLP probe adds only a few points over a linear one.
- DAS scored on the next prediction looks strong at every layer, including layer 0, where the model has not computed a state yet. The score levels off at a 2-dimensional subspace, the size of the prediction, while the Kalman state has 4 dimensions.
- Coast mode separates the two. At the last layer DAS reproduces the next prediction exactly (fidelity 0.99–1.00) while its extrapolated velocity is worse than no intervention (velocity fidelity −20 to −27, all six models). Swapping the full residual stream does the same. Across every layer and windows of up to 8 positions, velocity fidelity never passes 0.53 (one NoPE seed at layer 0 with an 8-position window) and is negative for every RoPE configuration. The models work velocity out from earlier positions instead of carrying it at the latest one.
- SAE features track position and velocity well, and features in untrained models of the same architecture score nearly as well on velocity.
- Steering along the velocity direction moves predictions 1.5–1.9 times too far with the wrong shape, and no small set of heads reproduces the response to a measurement gap.

Limits: one task, small models (4 layers, width 128), three seeds per architecture, and no error bars yet. [ROADMAP.md](ROADMAP.md) lists what comes next.

## The Model Zoo

Six 4-layer transformers, without positional embeddings (NoPE) or with RoPE, three seeds each, trained for 40,000 steps at learning rate 1e-3. Error is measured above the Bayes-optimal filter bank on a shared held-out set of 2,048 episodes:

| | NoPE | RoPE |
| --- | --- | --- |
| In distribution | 2.9–4.2% | 1.3–2.0% |
| 50% dropout | 8.4–14.8% | 7.7–9.8% |
| Double length, positions in training range | 63–71% | 1,800–16,900% |

The best fixed-window linear filter is 34% above optimal in distribution. Model details are in the [zoo's model card](https://huggingface.co/ahow2004/kalmanterp-zoo).

## Train Your Own

```bash
kalmanterp train --pos none --seed 0 --out runs/nope_s0
kalmanterp analyze --runs runs/nope_s0 --out analysis
```

The training defaults match the zoo (40,000 steps, learning rate 1e-3). `kalmanterp train` writes the weights, the run's eval set with full ground truth, residual-stream activations at every layer, and training and out-of-distribution metrics scored against both the oracle Kalman filter and the Bayes-optimal filter bank. `kalmanterp analyze` runs probes with controls, fixed-window linear baselines and head patching across a set of runs on one shared eval set, and saves the figures. `bash scripts/train_zoo.sh` rebuilds the whole zoo: six runs, the shared analysis and a zoo folder you can pass to `kalmanterp eval --zoo zoo`.

## The Task

- System: 2D constant-velocity target, state `[px, py, vx, vy]`, with noisy position measurements.
- Dropouts: each measurement goes missing with probability 0.2 (`--p_drop`). The model sees a zeroed measurement and a missing flag.
- Noise: measurement noise sd is drawn log-uniform in [0.3, 3.0] and process noise intensity in [0.01, 0.2], fresh for each episode.
- Answer key: an exact Kalman filter that knows each episode's noise levels, plus a Bayes-optimal filter bank (a static multiple-model filter over a 16×16 noise grid) that has to infer them like the model does.
- Model: causal transformer, 4 layers, 4 heads, width 128. Measurements enter through a linear projection with no tokenization, and the model predicts the next measurement.

## Related Work

- Akram and Vikalo, Transformers as Implicit State Estimators, TMLR 2026 (arXiv 2410.16546)
- Goel and Bartlett, Can a Transformer Represent a Kalman Filter?, 2024 (arXiv 2312.06937)
- Shai et al., Transformers Represent Belief State Geometry in Their Residual Stream, 2024
- HMM belief-state benchmark for transformer state-dynamics interpretability, 2026 (arXiv 2605.20824)
- Gupta, Arcuschin, Kwa and Garriga-Alonso, InterpBench, 2024 (arXiv 2407.14494)
- Geiger, Wu, Potts, Icard and Goodman, Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations, 2024 (arXiv 2303.02536)
- Makelov, Lange and Nanda, Is This the Subspace You Are Looking For? An Interpretability Illusion for Subspace Activation Patching, ICLR 2024 (arXiv 2311.17030)
- Kazemnejad, Padhi, Natesan Ramamurthy, Das and Reddy, The Impact of Positional Encoding on Length Generalization in Transformers, NeurIPS 2023 (arXiv 2305.19466)

## Citation

If you use kalmanterp, please cite it with the metadata in [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button gives BibTeX).

## Author

Austin Howard ([@ahow2004](https://github.com/ahow2004)). Questions and issues are welcome on this repo.

## License

MIT
