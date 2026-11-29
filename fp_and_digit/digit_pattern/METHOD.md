# Supervised MeanFlow for MNIST particle distributions

## What one sample means

One data sample is a two-dimensional particle position. A selected MNIST image defines a probability distribution over these positions. A cloud of independently generated positions reveals that image's handwriting.

Let c be the digit class, one of **3, 5, 7, 8, 9**. There is exactly one fixed local reference image per class. An ensemble uses one shared c. Internally, the labels map to embedding indices 0, 1, 2, 3, 4 in that order; the numerical digit value itself is not an embedding-table index.

The former ID:0 reference is preserved exactly as CLS:5. The other seven 5s are removed, and recognizable examples of 3, 7, 8, and 9 are stored alongside it. This learns five conditional distributions with one shared model. It does not learn an image-level latent distribution of arbitrary new handwriting styles. The number of particles at inference may differ from training because the transport operates pointwise. Reference selection is fixed independently of all particle/training/generation seeds.

## Target construction and random coupling

For pixel intensity I[p], define weights

`w[p] = I[p] * 1{I[p] >= 0.15 and I[p] > 0}`.

Sample a pixel with probability `w[p] / sum(w)`, then add independent uniform offsets in `[-0.45,0.45]` pixels on its two axes. Normalize pixel centers and offsets to `[-1,1]²` and flip the vertical axis. This randomness stays within foreground pixel cells; it does not add an unbounded Gaussian blur around the handwriting.

Create separate finite training and reference clouds with independent NumPy random streams. For every MeanFlow update, sample a class c, choose an observed training particle x from its cloud, and independently draw e from `N(0,I₂)`. Neither target coordinates nor classes depend on e. This is the conventional independent coupling conditional on c.

The implementation defaults to new e on every update. A configurable short refresh period permits noise reuse without freezing the targets. Final evaluation and notebook generation use newly sampled Gaussian clouds.

## Standard MeanFlow objective

Use the paper's convention: t=0 is data and t=1 is noise. For independently paired x and e, construct

\[
z_t=(1-t)x+te,\qquad v=e-x.
\]

The network predicts average velocity `u_theta(z_t,r,t,c)` for the interval `[r,t]`. Hold c and r fixed in the total derivative:

\[
D_tu_\theta=\partial_z u_\theta\,v+\partial_tu_\theta.
\]

Compute it with `torch.func.jvp` using tangents `(v,0,1)`. The regression target is

\[
y=\operatorname{stopgrad}\left[v-(t-r)D_tu_\theta\right],
\qquad \mathcal L=\mathbb E\|u_\theta(z_t,r,t,c)-y\|^2.
\]

The target and its JVP have no parameter gradient. A separate forward pass supplies the differentiable prediction. On the diagonal r=t, this reduces exactly to ordinary flow-matching velocity regression against e-x. There are no self-generated endpoint targets, classification terms, rendering terms, or pixel templates in this objective.

The demonstration uses **uniform time sampling**, with 75% diagonal pairs r=t. Their time is uniform on [0,1]. Of the remaining 25%, half are fixed to (r,t)=(0,1) and half are sorted independent uniform draws. This gives direct training coverage at the sampling interval and near thin strokes. It changes the time-sampling recipe, not the MeanFlow identity or the independent data/noise coupling.

For the paper-style time sampler, pass `--time-distribution logit_normal --endpoint-fraction 0`. It samples two logit-normal times (normal mean -0.4, standard deviation 1), sorts them, and sets r=t for 75% of samples. The optional `--adaptive-power p` applies the paper's stopped weight `(squared_error + 0.001)^(-p)`. The demonstration uses p=0, ordinary MSE. These choices are configurable and are recorded in the checkpoint.

The standard one-step sampler uses one network evaluation:

\[
\widehat x_i=e_i-u_\theta(e_i,0,1,c),\qquad e_i\overset{\text{iid}}\sim\mathcal N(0,I_2).
\]

For the supplied demonstration, use 16 evenly spaced intervals instead:

\[
z_r=z_t-(t-r)u_\theta(z_t,r,t,c),\qquad t=1,15/16,\ldots,1/16.
\]

This costs 16 network evaluations and reduces the sampling error of an imperfect average-velocity model. `sampling_steps=1` uses the exact one-step formula above. The training loss is unchanged; the demonstration does not establish successful one-step generation.

All i share c, while each e_i is independent. The network does not read the source MNIST image or target cloud at inference.

## Architecture and relation to the paper

The model is a four-layer SiLU MLP with width 128, sinusoidal embeddings for both times, and a learned class embedding. The demonstration additionally uses three sinusoidal frequency bands for each coordinate to represent narrow strokes. A residual output is added to an analytic Gaussian-contraction field with initial scale 0.45. This initializes a smooth contraction and does not constrain the learned endpoint to a Gaussian.

| Aspect | This implementation | Standard MeanFlow formulation |
|---|---|---|
| Prior | Independent 2D standard normal particles | Gaussian noise in the data space |
| Observed data | MNIST-derived particle coordinates | Samples from a target dataset |
| Pairing | Independent noise/target draws conditional on class | Independent noise/data coupling |
| Network output | Average velocity with r and t | Average velocity with r and t |
| Training identity | Stopped JVP regression target with plain MSE | Same identity, Eq. 11; adaptive weighting is optional |
| Time sampling | Uniform, 75% diagonal, 12.5% full interval | Paper experiments use logit-normal times |
| Sampling | 16 interval updates by default; optional `e-u(e,0,1,c)` | One average-velocity update is the central goal |
| Backbone | Small pointwise conditional MLP | Architecture depends on data, e.g. an image backbone |
| Visualization | 28×28 Gaussian density renderer after generation | Not prescribed by MeanFlow |

The previous classifier-driven project used a different source of supervision: classifier reward and a regularizer involving its own generated endpoints. The present implementation has explicit observed targets and uses the standard supervised MeanFlow identity. It is a particle adaptation, not a reproduction of the paper's ImageNet benchmark or full experimental recipe.

## DeepParticle refinement

With MeanFlow frozen, draw a fresh cloud from the Gaussian prior and use the configured MeanFlow sampler to obtain positions `x_i` for a single digit. Independently draw the same number of training particles `y_j` from that digit. A residual network takes each `x_i` and a learned digit embedding and returns `q_i = x_i + 0.1 h(x_i,c)`. The zero-initialized output layer makes the initial map the identity.

At every update, solve the minimum-cost one-to-one assignment between the corrected points and targets using squared Euclidean cost. With the minimizing permutation held fixed, differentiate the mean matched squared distance plus `0.001 * mean_i ||q_i - x_i||²`. This implements the exact minibatch OT option from the Fokker–Planck corrector. Classes are reshuffled after each complete cycle. At inference, apply the learned corrector once to each MeanFlow endpoint.

## Rendering and evaluation

Comparison figures have one column per class (3, 5, 7, 8, 9). A two-stage checkpoint shows the fixed reference, target particles, MeanFlow particles, Two-step particles, and the pixelized final cloud. A MeanFlow checkpoint omits the corrector row. This transposes the panel arrangement without reflecting or rotating the digits.

`GaussianRasterizer` places a smooth Gaussian kernel at every generated position, sums and normalizes by particle count, then maps density to grayscale with `1-exp(-ink_scale*density)`. It outputs `[B,1,28,28]`. The display uses the same coordinates as the scatter plot. Rendering is differentiable but is not used to train this model.

Metrics use 128 random one-dimensional projections and the RMS discrepancy between sorted projected samples (Monte Carlo sliced W2). Coordinates are measured in the normalized domain, not pixels. This diagnostic is not full two-dimensional Wasserstein distance or a recognition score. Comparisons use held-out particles from selected images, not held-out MNIST images. Visual inspection remains necessary.

Reference: Geng et al., [Mean Flows for One-step Generative Modeling](https://arxiv.org/abs/2505.13447), 2025, Eq. 11 and the training/sampling algorithms.
