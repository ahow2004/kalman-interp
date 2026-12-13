# Roadmap

Work planned beyond the current release, roughly in priority order.

## Broader Ground Truth

### A Second Task

Every result so far comes from one linear-Gaussian tracking task. The next task is nonlinear: bearing-and-range tracking or a coordinated-turn target, where the extended Kalman filter or a particle filter is the reference. This tests whether tool behavior holds when the optimal algorithm itself is approximate and nonlinear. A third candidate is a switching (IMM) task, which adds a discrete hidden mode next to the continuous state.

### Larger Models

The zoo is 4 layers at width 128. A second zoo at 8 layers and width 512 checks whether the findings, the DAS illusion at early layers in particular, survive scale or are small-model effects.

### More Architectures

Position schemes beyond NoPE and RoPE (ALiBi, learned absolute) and a non-transformer baseline (a small GRU or state-space model) that is recursive by construction, as a reference for what a true recursive state looks like to each tool.

## More Tools Scored

- Transcoders and attribution graphs (Anthropic's open-source circuit-tracer), scored on whether the traced graph matches how the filter weights recent and old measurements.
- SAE variants beyond TopK and the standard L1 SAE (JumpReLU, Matryoshka, gated), to see which recover the Kalman variables best. Most dictionary features die on this task at every size tried, which suggests the residual stream is too low-dimensional for wide dictionaries; variants that handle dense continuous variables are the interesting test.
- Steering beyond difference of means: optimized steering vectors and DAS-derived directions, scored with the same exact counterfactual.
- Edge-level attribution patching (EAP) and ACDC. The current circuit scoring ranks whole heads, and no small head set is faithful; edge-level methods test whether a sparse circuit exists at finer grain. ACDC also gives a direct comparison with InterpBench.
- Output lens: decode each layer's running prediction and check where it converges on the filter's answer.
- DAS illusion checks: apply the diagnostics for illusory subspaces described by Makelov et al. (2023). Coast-mode scoring and swap windows of up to 8 positions are in place (v0.3.1); the next step is interventions over the whole history and a DAS objective trained on velocity directly, to find where velocity lives.

## Monitoring and Model Organisms

Train models with planted covert behaviors whose location and size are known exactly: a hidden gain drift, a trigger on a specific measurement pattern, or a bias that activates only during maneuvers. Then score whether white-box monitors built from the tools above detect them, and how early. This is the AI-safety end goal of the benchmark: a test of monitors where the ground truth about the hidden behavior is known.

## Open Questions From Current Results

- Uncertainty encoding. Linear probes recover about half of the filter's covariance and gain variance. Whether the rest is stored nonlinearly or in a form other than the Kalman covariance is the main open question.
- Length generalization. RoPE models break on sequences twice as long as training, consistent with Kazemnejad et al. (2023). A translation-relative input encoding would separate length effects from coordinate-range effects cleanly.
- NoPE late-sequence drift. In the first sweep, NoPE error rose toward the end of the sequence, which a true recursive filter would not do.
- Distributed state. Swapping the full residual stream at a single timestep recovers only about 57% of the counterfactual effect, and in coast mode it transfers no velocity at all. The models appear to compute velocity by comparing positions across time instead of carrying it forward. Confirming this at the level of attention heads is open.

## Infrastructure

- Multi-seed error bars on every tool score.
- A public leaderboard of tool scores.
- Hugging Face model cards per model, and a `kalmanterp eval --all` command that runs every scored tool.
