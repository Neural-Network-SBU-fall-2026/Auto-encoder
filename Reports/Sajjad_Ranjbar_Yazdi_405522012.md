---
title: "CIFAR-10 Representation Learning"
subtitle: "Autoencoders, Variational Autoencoders, and Attribute-Based Zero-Shot Classification"
author:
  - "Sajjad Ranjbar Yazdi"
  - "Student ID 405522012"
  - "Neural Network, Fall 2026"
  - "Dr. Kheradpisheh"
date: "26 November 2026"
lang: en
fontsize: 11pt
geometry:
  - a4paper
  - margin=20mm
colorlinks: true
linkcolor: black
urlcolor: blue
header-includes:
  - \usepackage{float}
  - \usepackage{array}
  - \floatplacement{figure}{H}
  - \usepackage{fancyhdr}
  - \pagestyle{fancy}
  - \fancyhead{}
  - \fancyhead[L]{\small Autoencoders and Variational Autoencoders}
  - \fancyhead[R]{\small 405522012}
  - \fancyfoot[C]{\thepage}
  - \setlength{\headheight}{14pt}
  - \setlength{\emergencystretch}{3em}
---

# Part II-A — Theory and observed results

## Experimental question and protocol

This experiment asks how reconstruction learning and variational regularization
affect visual representations, image reconstruction, and transfer to classes
excluded from training. The ordinary autoencoder (AE) and variational
autoencoder (VAE) share a convolutional backbone. Both learn from CIFAR-10
classes 0–6, comprising airplane, automobile, bird, cat, deer, dog, and frog.
Horse, ship, and truck, classes 7–9, are withheld from representation and
semantic-mapper fitting. Their official test images are used only for the
prescribed unseen evaluation. The conclusion concerns this executed run
and this three-class attribute-transfer protocol.

CIFAR-10 contains 50,000 training and 10,000 test RGB images at 32 by 32
pixels. A seed-42 stratified split reserves 1,000 training images per seen
class for validation and uses the remaining 4,000 per seen class for fitting.
The resulting sets have 28,000 training images, 7,000 validation images, and
3,000 unseen test images. The 15,000 official training images belonging to
unseen classes are excluded. The separate 7,000 seen-class test images are
also excluded from model selection. `ToTensor` maps pixels to [0, 1]
without resizing or augmentation. A fixed seen-validation example from each
class is used for reconstruction grids. The walks use the same airplane
and frog validation examples for both models.

The Toronto download endpoint was unavailable through the cloud proxy.
Original CIFAR-10 batches were therefore downloaded from a pinned GitHub
mirror. All seven data/metadata files passed the official checksums in
torchvision before loading with `torchvision.datasets.CIFAR10`. The mirror
revision and download procedure are recorded in the notebook. This preserves
the standard CIFAR-10 data and split.

The supplied notebook refers to an attribute table but does not include
attribute values. I therefore specify a ten-property class-description
table in the completed notebook, before evaluation. Its properties are
animal, vehicle, flight, water association, fur, hooves, wheels, pet status,
relative size, and cargo carrying. Binary properties and coarse values
between zero and one are used. Horse is described as a large furry hoofed
animal, ship as a large water-associated cargo vehicle, and truck as a
large wheeled cargo vehicle. These subjective descriptions are a material
experimental choice. Both models use exactly the same table.

![The ten CIFAR-10 classes, shown before fitting.](../results/figures/class_examples.png){width=90%}

## Architecture, optimization, and measured outcomes

Each encoder uses three 4-by-4 stride-2 convolutions with channel widths
16, 32, and 64 and ReLU activations. Its 64-by-4-by-4 output is flattened
into 1,024 features. The AE maps these features to a 128-dimensional code.
The VAE has two separate 128-output heads for its mean and log variance.
The shared decoder design projects a code back to 64 by 4 by 4 and applies
three mirrored transpose convolutions, finishing with a sigmoid. The model
configuration exposes input channels, image size, convolutional widths,
and latent dimension. Alternate grayscale and image-size shape checks
also execute successfully.

| Latent dimension | AE parameters | VAE parameters |
|---:|---:|---:|
| 32 | 150,211 | 183,011 |
| 128 | 346,915 | 478,115 |
| 256 | 609,187 | 871,587 |

Increasing latent dimension adds encoder-head and decoder-projection
parameters. For each additional coordinate this architecture adds 2,049
AE parameters and 3,074 VAE parameters. A 32-value bottleneck limits
capacity more than a 256-value bottleneck, but neither dimensionality
alone nor a larger parameter count guarantees class separation.

Both models train for 24 complete epochs with batch size 128, Adam with
betas (0.9, 0.999), zero weight decay, and a cosine learning-rate schedule
from 0.001 to 0.0001. DataLoader order is seeded identically across the
two runs. The CPU execution uses two PyTorch threads and two loading
workers. This is a limited single-seed training budget. Checkpoints are
selected using seen-validation data alone. Training histories, exact
split indices, model weights, mapper arrays, and fixed test predictions
are retained in `results/`.

The completed Part I results table follows. AE objective values are
reconstruction SSE per image. VAE objective values are sampled
reconstruction SSE plus KL at the final weight of one. The two objective
columns measure different quantities.

\begingroup
\small
\setlength{\tabcolsep}{3pt}
\begin{table}[H]
\centering
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{.10\linewidth}>{\raggedright\arraybackslash}p{.10\linewidth}>{\raggedright\arraybackslash}p{.16\linewidth}>{\raggedright\arraybackslash}p{.13\linewidth}>{\raggedright\arraybackslash}p{.22\linewidth}>{\raggedright\arraybackslash}p{.22\linewidth}@{}}
\toprule
Model & Latent dimension & Best validation objective & Unseen ZSL accuracy & Reconstruction observation & Latent-walk observation \\
\midrule
Vanilla AE & 128 & 21.622 & 52.57\% & Color and coarse edges retained, fine texture blurred. & Gradual pixel changes with ambiguous mixtures. \\
\addlinespace
VAE & 128 & 74.858 & 53.20\% & Stronger blur and loss of object detail. & Gradual changes through smoother, blurry mixtures. \\
\bottomrule
\end{tabular}
\end{table}
\endgroup

The selected AE checkpoint is from epoch 24, and the selected
VAE checkpoint is from epoch 24. Evaluating deterministic codes
over all 7,000 validation images gives AE SSE 21.622 and VAE
posterior-mean SSE 45.392 per image. The latter removes sampling
noise and differs from the expected sampled reconstruction term used in
the VAE objective.

## Reconstruction objectives and information allocation

The ordinary AE minimizes

$$
\mathcal L_{AE}=\frac{1}{B}\sum_{i=1}^B
\|x_i-d_\theta(e_\phi(x_i))\|_2^2.
$$

The squared difference is summed over all 3,072 pixels/channels of an image
and then averaged over the batch. This encourages a code retaining
information useful for pixel prediction. It gives no explicit reward for
matching a simple latent probability distribution or separating semantic
classes. For an invertible change of code coordinates, the encoder and
decoder can compensate for one another while producing the same
reconstructions. Good pixel reconstruction therefore does not uniquely
determine latent geometry.

The VAE uses a diagonal Gaussian approximate posterior
$q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\operatorname{diag}\sigma^2_\phi(x))$
and a standard normal prior. Its objective is

$$
\mathcal L_{VAE}=\mathbb E_{q_\phi(z\mid x)}\|x-d_\theta(z)\|_2^2
+\beta D_{KL}\!\left(q_\phi(z\mid x)\|\mathcal N(0,I)\right),
$$

$$
D_{KL}=\frac12\sum_j
\left(\mu_j^2+\exp(\log\sigma_j^2)-1-\log\sigma_j^2\right).
$$

Sampling $z=\mu+\exp(\tfrac12\log\sigma^2)\odot\epsilon$ with
$\epsilon\sim\mathcal N(0,I)$ separates parameter-dependent computation
from fixed-distribution noise, allowing backpropagation through the sample.
KL is summed over 128 coordinates per image and averaged over the batch,
matching the stated reconstruction reduction. At beta one this SSE
convention corresponds to a fixed isotropic Gaussian observation variance
of one half, up to additive constants. Changing the likelihood variance
would change the relative influence of reconstruction and KL. [1]

The extra cost for an informative, narrow posterior can lead the VAE to
discard details that reduce pixel error only slightly. Squared error also
favors conditional averages when multiple fine-scale appearances are
compatible with a compressed code. These mechanisms can produce blur.
The AE can retain more information without paying KL for it, although its
small decoder, limited training, and squared error can also lose texture.
Decoder capacity, optimization, observation model, and loss reduction can
change which model looks sharper. The general theory does not guarantee
an AE advantage in every setting. [1]

![AE reconstruction objective over all epochs.](../results/figures/ae_training.png){width=72%}

![Fixed seen-validation originals and AE reconstructions.](../results/figures/ae_reconstructions.png){width=98%}

In this run the AE retains more detail than the VAE in the fixed validation grid, and its deterministic validation SSE is also lower. The AE preserves the blue automobile's color and broad outline, the cat's dark ears, and much of the airplane's strong edge pattern. It loses the dog's thin red harness and the deer's fine body outline against foliage. Both grids are blurred, with the VAE reducing the deer and dog examples to especially vague color patches, so the numerical difference has visible counterparts without establishing that every AE reconstruction is better.

## KL warm-up and its observed effect

The VAE warm-up uses beta 0, 0.2, 0.4, 0.6, 0.8, and 1 over epochs 1–6,
then holds it at one. Early reconstruction learning can establish useful
image-dependent codes before the full regularization pressure applies.
Beta changes the penalty applied to KL and does not prescribe a monotonic
trajectory for the measured KL itself. All checkpoint comparisons use the
fixed final-beta objective. Validation uses a fixed Monte Carlo noise seed,
so a fresh noise draw does not dominate epoch-to-epoch comparisons.

![VAE objectives, reconstruction, and KL recorded separately.](../results/figures/vae_training.png){width=100%}

At epoch 1, when beta is zero, validation KL is 756.658 nats per image and reconstruction SSE is 64.658. Introducing beta 0.2 reduces KL to 50.629 at epoch 2, while reconstruction temporarily increases to 67.651. By epoch 6, KL is 20.272 and reconstruction is 59.821. At epoch 24 they are 20.544 and 54.314, giving the selected target-beta objective 74.858. Thus KL falls sharply during warm-up and then remains near 20, while reconstruction continues improving. This behavior is consistent with regularization restricting information after the initially unpenalized epoch. It does not imply that KL always decreases under warm-up.

![VAE originals and reconstructions obtained from posterior means.](../results/figures/vae_reconstructions.png){width=98%}

## Latent geometry, interpolation, and prior generation

The two walks linearly interpolate nine points between the same seen
airplane and frog examples. The displayed endpoint reconstructions are
decoded codes, so their differences from the original endpoint images are
reconstruction errors rather than interpolation errors. The AE has no
density penalty in unoccupied regions between encoded samples. A decoder
can vary continuously along a line while producing image mixtures that
do not correspond to recognizable objects.

The VAE regularizer discourages extreme posterior means and variances and
trains the decoder on a stochastic neighborhood of each encoded example.
This can make neighboring codes more consistently decoded, but it does
not prove that every interpolated code has substantial training support.
One useful decomposition is

$$
\mathbb E_x D_{KL}(q(z\mid x)\|p(z))
=I_q(X;Z)+D_{KL}(q(z)\|p(z)).
$$

The penalty constrains both retained information and aggregate-posterior
mismatch. Finite capacity and finite optimization still leave mismatch.
In a 128-dimensional Gaussian, typical norms concentrate around
$\sqrt{128}$, so a straight chord can enter lower-radius regions even
when its endpoints look typical. Moreover, posterior means are not
themselves samples from the full aggregate posterior. Smoothness, density,
and semantic meaning are distinct properties. [1]

![AE interpolation, with nine decoded points between original endpoints.](../results/figures/ae_walk.png){width=100%}

![VAE posterior-mean interpolation using identical original endpoints.](../results/figures/vae_walk.png){width=100%}

Both displayed walks change gradually without an obvious single abrupt jump. Across successive steps, pixel RMS changes range from 0.0489 to 0.0596 for the AE and from 0.0443 to 0.0602 for the VAE. Their overlapping ranges do not establish a numerical smoothness advantage for either model. Around t=0.5 the AE still mixes the airplane's vertical edge pattern with the frog image's darker background. The VAE midpoint is more blurred and has even less identifiable object structure. These intermediate images are ambiguous mixtures, and the figures cannot establish a plausible natural-image manifold or a meaningful airplane-to-frog semantic transformation.

A VAE specifies a generative process, drawing $z\sim\mathcal N(0,I)$
and decoding it. Its prior-sample quality depends on the learned model
and on posterior/prior agreement. An ordinary AE supplies no prescribed
code prior, so arbitrary standard-normal draws need not resemble its
encoded data. Learning an empirical latent distribution would be an
additional modeling step. [1]

![Sixteen VAE prior samples with a fixed sampling seed.](../results/figures/vae_prior_samples.png){width=70%}

The prior samples resemble the seen data in broad color statistics, such as brown/green backgrounds, blue-gray regions, and central light or dark masses. Most lack a clearly identifiable object, thin boundaries, or realistic texture. This is weak evidence of learned low-frequency appearance and limited evidence of useful object generation. The observation agrees with the severe compression visible in the VAE reconstruction grid and the small model/training budget, without proving a unique cause.

## Attribute-based transfer to unseen classes

For each model, deterministic seen-training codes are standardized using
training statistics and mapped to the fixed class-attribute vectors by
multivariate ridge regression with alpha 100. The VAE uses $\mu(x)$, which
removes stochastic variation from both mapper fitting and inference. For
an unseen test image, the model predicts a semantic vector and selects
the highest cosine similarity among the three unseen attribute prototypes.
All predictions are saved before the labels are used for accuracy,
precision, recall, and confusion matrices. The official unseen labels
serve only to define the required evaluation subset and to score it.

This is label-zero-shot transfer because neither network nor semantic
mapper fits horse, ship, or truck examples. Their descriptions still
provide information about their identities. The mapper learns associations
between visual reconstruction features and properties present in seven
seen classes. It has no guarantee of recovering causal object properties
or extrapolating the same relationships to a novel class. Coarse background
color and shape can predict attributes within the seen set while failing
on unseen combinations.

| Model | Class | Precision | Recall | Support |
|---|---|---:|---:|---:|
| AE | horse | 0.569 | 0.888 | 1,000 |
| AE | ship | 0.451 | 0.037 | 1,000 |
| AE | truck | 0.480 | 0.652 | 1,000 |
| VAE | horse | 0.571 | 0.899 | 1,000 |
| VAE | ship | 0.561 | 0.046 | 1,000 |
| VAE | truck | 0.484 | 0.651 | 1,000 |

Each class has 1,000 test images, so uniform random guessing has expected
accuracy 33.33%. The observed values are 52.57% for the AE and
53.20% for the VAE, a VAE-minus-AE difference of +0.63
percentage points. This single run and three candidates provide limited
evidence about broader generalization.

\begin{figure}[H]
\centering
\includegraphics[width=0.48\textwidth]{../results/figures/ae_confusion.png}
\hfill
\includegraphics[width=0.48\textwidth]{../results/figures/vae_confusion.png}
\caption{AE and VAE unseen-class confusion matrices with identical evaluation images.}
\end{figure}

The AE correctly identifies 888 horses, 37 ships, and 652 trucks. The corresponding VAE counts are 899, 46, and 651. Ship recall is only 3.7% for the AE and 4.6% for the VAE. In particular, 606 AE ship predictions and 599 VAE ship predictions are trucks. Both prototypes share the vehicle, large, and cargo properties, while water association and wheels are important distinguishing entries. A linear mapper trained on small seen frogs as the main water-associated class has weak evidence for the conjunction of a large cargo vehicle and water. This supplies a plausible explanation for the confusion, although it is not a causal diagnosis without an attribute ablation. The VAE improves overall accuracy by only 0.63 percentage points, despite much worse reconstruction SSE, showing that pixel fidelity and this transfer metric need not rank models identically.

The hand-designed table has only seven distinct seen target vectors,
despite thousands of individual image examples. It cannot express all
variations of appearance, pose, background, or fine-grained relations.
Relative size and cargo carrying are especially difficult to infer from
32-pixel images. Linear regression can also map images toward the semantic
mean and favor one prototype. Changing the attribute geometry would change
the classifier. A lower reconstruction error would therefore be insufficient
evidence for a better semantic representation.

## Scope and limitations

The fixed 32-pixel resolution loses object detail before learning begins.
The small architecture and 24-epoch budget limit both models, and no
multi-seed comparison is available. One Monte Carlo sample estimates VAE
validation reconstruction, while displayed VAE grids use posterior means.
Only three unseen candidates are tested, without competition from seen
classes. The manually specified descriptors and linear mapping impose a
much narrower form of transfer than modern models trained with large
image/text corpora. Qualitative figures are selected by a fixed rule,
but a few examples and a single interpolation cannot characterize the
whole data distribution.

The measurements show a trade-off between reconstruction detail and the regularized stochastic representation in this configuration. They also show that the two models can have nearly identical transfer failures despite substantially different reconstruction errors. Both reconstruct broad appearance and produce continuous decoded paths, but neither the walks nor the prior grid demonstrate consistently recognizable generated objects. These conclusions follow from the recorded evidence and remain specific to the fixed split, attributes, architecture, and training budget.

\newpage

# Part II-B — KL trade-offs and modern image autoencoders

## What the KL coefficient controls

A small KL weight lets an encoder transmit detailed image-dependent codes,
often improving reconstruction at the cost of a less regular aggregate
latent distribution. A large weight can suppress information about the
input. In posterior collapse, $q_\phi(z\mid x)$ approaches the prior for
many or all inputs and the decoder makes little use of the code. KL near
zero is one diagnostic, alongside checking whether reconstructions depend
on the input and how individual dimensions vary. A positive total KL by
itself does not show that every coordinate is useful. Our warm-up and
the observed nonzero KL 20.544 nats per image at epoch 24 provide
evidence about the actual run, while the reconstruction and prior figures
show what that information budget permits. [1]

Beta is inseparable from the definitions of its neighboring terms. Our
reconstruction sum covers 3,072 pixel/channel values. Dividing that term
by 3,072 while keeping summed KL would require dividing beta by 3,072
to preserve the same relative objective. Thus our beta one becomes about
$3.26\times10^{-4}$ under pixel-mean reconstruction with summed KL.
Additional changes occur if KL is averaged over latent coordinates,
the observation variance is learned, or perceptual/adversarial terms
are introduced. Coefficients should be compared together with these
conventions, the architecture, and the intended use.

## Conventional VAE and latent-diffusion compression

The official PyTorch MNIST example uses a 784–400 MLP encoder with a
20-value mean and log variance, a mirrored MLP decoder, sigmoid pixels,
and a summed Bernoulli reconstruction loss plus summed KL with coefficient
one. It uses Adam at $10^{-3}$ and batch size 128 by default. Both terms
are summed over the batch in that implementation. Our CIFAR-10 run also
ends at beta one, with Gaussian/SSE reconstruction and batch averaging
instead. Neither coefficient establishes a universal setting. [1, 3]

Modern latent generative systems can use a regularized autoencoder as
a perceptual compression stage. Rombach et al. train a generative diffusion
model in the compressed space, retaining a decoder back to image pixels.
The latent can be a spatial feature map. In the official
`autoencoder_kl_32x32x4.yaml` configuration, 256-by-256 RGB images are
encoded into four 32-by-32 latent channels, or 4,096 scalar coordinates.
The convolutional hierarchy uses base width 128, multipliers [1, 2, 4, 4],
and two residual blocks per level. Its KL coefficient is $10^{-6}$,
with a pixel/perceptual loss and an adversarial contribution introduced
after step 50,001. The loss implementation sums reconstruction and KL
over spatial/channel dimensions and averages over the batch. Its
perceptual term, reconstruction scaling, and adaptive adversarial weight
change the relevant gradient scales. [2, 4, 6]

The six-order coefficient difference from beta one reflects different
objectives and goals, as well as dimensions and reductions. The diffusion
stage learns a flexible distribution of encoded images, while the first
stage prioritizes useful perceptual compression. Its decoder alone need
not make high-quality images from arbitrary standard-normal codes.
The small KL weight is a regularizer in this composite loss and cannot
be transplanted into this assignment without considering its scaling.
[2, 4, 6]

\newpage

## Learning-rate choices with their training context

| Setting | Data and objective | Optimizer and learning rate |
|---|---|---|
| This executed experiment | CIFAR-10 32 by 32, three-level conv AE/VAE, 128-value code, summed SSE and KL | Adam (0.9, 0.999), batch 128, 0.001 cosine-decayed to 0.0001, 24 epochs |
| Official PyTorch example | MNIST 28 by 28, MLP VAE, 20-value code, summed BCE and KL | Adam at 0.001, default batch 128 [3] |
| Official LDM first-stage config | ImageNet-derived 256 by 256, spatial KL autoencoder, perceptual/pixel and adversarial objective | Adam (0.5, 0.9), base LR $4.5\times10^{-6}$, batch 12, gradient accumulation 2 [4–6] |

The LDM training script enables learning-rate scaling by default. It sets
the effective rate to base rate times batch size times device count times
gradient accumulation. This configuration therefore gives
$4.5\times10^{-6}\times12\times2\times G=1.08\times10^{-4}G$ for $G$
devices. One device gives $1.08\times10^{-4}$, and eight devices give
$8.64\times10^{-4}$. These are calculated examples of the code's scaling,
rather than a claim about the hardware used for released weights.
Disabling `scale_lr` uses the unscaled base value. [5, 6]

Learning rate depends on batch size, loss reductions, optimizer moments,
initialization, architecture, scheduling, and adversarial training dynamics.
The dataset name alone cannot identify it. The reported source settings
are concrete examples for their own training setups, and our chosen
schedule is documented as the configuration of this single run.

\newpage

# References

1. D. P. Kingma and M. Welling. *Auto-Encoding Variational Bayes*.
   ICLR 2014. The Gaussian posterior, reparameterized estimator, and
   variational objective used here follow this paper.
   <https://arxiv.org/abs/1312.6114>

2. R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer.
   *High-Resolution Image Synthesis with Latent Diffusion Models*.
   CVPR 2022. This paper describes perceptual first-stage compression
   and diffusion in a learned latent space.
   <https://arxiv.org/abs/2112.10752>

3. PyTorch contributors. Official `pytorch/examples`, `vae/main.py`.
   MNIST architecture, summed BCE plus KL, batch size, and Adam rate.
   Revision `acc295dc7b90714f1bf47f06004fc19a7fe235c4`.
   <https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/vae/main.py>

4. CompVis. Official latent-diffusion
   `configs/autoencoder/autoencoder_kl_32x32x4.yaml`. ImageNet-derived
   data setup, architecture, base rate, and KL/discriminator coefficients.
   Revision `a506df5756472e2ebaf9078affdde2c4f1502cd4`.
   <https://github.com/CompVis/latent-diffusion/blob/a506df5756472e2ebaf9078affdde2c4f1502cd4/configs/autoencoder/autoencoder_kl_32x32x4.yaml>

5. CompVis. Official latent-diffusion `main.py`. The `scale_lr` option
   and batch/device/accumulation scaling rule at the same revision.
   <https://github.com/CompVis/latent-diffusion/blob/a506df5756472e2ebaf9078affdde2c4f1502cd4/main.py>

6. CompVis. Official latent-diffusion `ldm/models/autoencoder.py` and
   `ldm/modules/losses/contperceptual.py`. Adam settings, reconstruction
   and KL reductions, perceptual loss, and adversarial weighting at the
   same revision. Implementation sources inspected 26 November 2026.
   <https://github.com/CompVis/latent-diffusion/blob/a506df5756472e2ebaf9078affdde2c4f1502cd4/ldm/models/autoencoder.py>
   <https://github.com/CompVis/latent-diffusion/blob/a506df5756472e2ebaf9078affdde2c4f1502cd4/ldm/modules/losses/contperceptual.py>
