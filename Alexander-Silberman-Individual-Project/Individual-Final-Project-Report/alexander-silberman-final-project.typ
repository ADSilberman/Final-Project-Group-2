// Individual final project report, DATS 6312 (Group 2). Compile from this folder:
//   typst compile alexander-silberman-final-project.typ
// Figures: python Alexander-Silberman_Individual-Project/Code/report_figures.py (from the repo root; it reads the
//   copied results in ../Code/Autoencoder/Results, from the unmerged origin/autoencoder branch)
//   python Alexander-Silberman_Individual-Project/Code/topology_example.py (the two topology figures in Methods;
//   needs Code/Data from the group's DataPrep.py)

#set document(title: "Topological features and autoencoders for medical specialty classification",
  author: "Alexander Silberman")
#set page(paper: "us-letter", margin: 1in, numbering: "1")
#set text(size: 11pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show figure.where(kind: table): set figure.caption(position: top)
#set figure(placement: auto)
#show table: set par(justify: false)
#show link: underline

#import "figures/architecture.typ": diagram   // the autoencoder figure, also compiled on its own for the group report

// Marks what still needs the author's input; remove every one before submitting.
#let todo(body) = box(fill: rgb("#fff3cd"), inset: 4pt, radius: 2pt)[*TODO:* #body]

#align(center)[
  #text(16pt, weight: "bold")[Topological features and autoencoders for medical specialty classification]
  #v(4pt)
  Individual final project report \
  DATS 6312 Natural Language Processing, Group 2 \
  #v(4pt)
  Alexander D. Silberman \
  2026-12-08
]

= Introduction

Clinical notes are long and unstructured, so sorting them by medical specialty takes time. Our group built NLP
models that classify medical transcriptions by specialty and summarize them, using the
medical-transcription-instruct dataset @datafog_mti: 38,924 instruction-output pairs built from 2,357 unique
notes. The shared `DataPrep.py` splits the notes 80/20, so all tasks of a note sit on the same side.
Classification uses 2,285 labelled notes in 21 classes, 1,827 for training and 458 for testing, scored with
macro-F1 and Cohen's $kappa$ as planned in our proposal.

The work had four parts. Dania Salman wrote the shared data preparation and evaluation scripts, the rule-based,
TF-IDF and hybrid classifiers and their multi-label versions. Anushka Salvi built the BiGRU and BiLSTM
classifiers, and Chinaza Belolisa the summary generators (a lead baseline, a GRU Seq2Seq with attention and
copying, and a fine-tuned T5). Each also added their models to the Streamlit demo app. My part was a
_topological autoencoder_: I tested whether the shape of a note, measured with persistent homology, helps
classify its specialty. I also converted the data preparation to multi-label, which the group's multi-label
models train on, and built the first version of the Streamlit app.

In the last few days of the project, I claimed responsibility for transformer work; due to time conflicts, I was ultimately unable to work on such.

= Methods

Word counts ignore the order of a note. Persistent homology describes the shape of a cloud of points, so I
turned each note into a point cloud, summarized its shape as a fixed-length vector, and fed that vector with
TF-IDF into an autoencoder.

*Persistent homology.* Persistent homology comes from topological data analysis
@edelsbrunner2002persistence @carlsson2009topology, and Zhu first used it on text, treating a document as a
path of overlapping word windows @zhu2013persistent. For a point cloud $X$ and a scale $r$, the
Vietoris-Rips complex joins every set of points that are all within $r$ of each other:

$ "VR"_r (X) = {sigma subset.eq X : d(x_i, x_j) <= r "for all" x_i, x_j in sigma}. $ <eq-rips>

As $r$ grows from 0, connected pieces merge and loops open and close. Each such feature is born at a
scale $b_i$ and dies at $d_i$, and its persistence is $ell_i = d_i - b_i$. Homology dimension 0 ($H_0$)
tracks connected pieces and dimension 1 ($H_1$) loops; the set of pairs $(b_i, d_i)$ is the persistence
diagram, computed here with GUDHI @gudhi. @fig-rips shows the complex for one note at three values of $r$.

#figure(
  image("figures/topology_rips.svg", width: 100%),
  caption: [The Vietoris-Rips complex (@eq-rips) of one training note's window cloud (@sec-work), GI
    Consultation - 1 (Gastroenterology), at three scales $r$. Each point is a 30-word window; windows within $r$
    of each other are joined by an edge, and three mutually close windows fill a triangle. At $r = 0.70$ the
    windows form 10 pieces. At $r = 1.06$ they form one piece around a loop (blue), born at $r = 0.78$, that runs
    from window 9, where the history says the symptoms resolved on a gluten-free diet, through the allergies,
    operations, social and family history, to window 22, where the review of systems returns to the diet. At
    $r = 1.33$ the last triangle (light blue) fills it in. The layout is a 2-D projection; the edges use the
    true distances.],
) <fig-rips>

*From diagrams to vectors.* A classifier needs vectors of one length, but each note's diagram has a different
number of points. I used three standard vectorizations: the Betti curve, which counts the features alive at
each scale; persistence landscapes @bubenik2015landscapes, the $k$-th largest "tent" over the bars; and the
persistence image @adams2017images, a Gaussian $phi$ at each (birth, persistence) point weighted by its
persistence, so long-lived loops count more than noise:

$ beta(r) &= abs({i : b_i <= r < d_i}), \
  lambda_k (r) &= op("kmax", limits: #true)_i max(0, min(r - b_i, d_i - r)), \
  rho(u) &= sum_i ell_i thin phi_((b_i, ell_i))(u). $ <eq-vectors>

Here kmax takes the $k$-th largest value. Each diagram also gives summary statistics, among them its
persistence entropy $E = -sum_i p_i log p_i$ with $p_i = ell_i \/ sum_j ell_j$. @fig-vectors shows the
diagram and all three vectorizations for the note of @fig-rips.

#figure(
  image("figures/topology_vectors.svg", width: 92%),
  caption: [The same note's persistence diagram and its vectorizations (@eq-vectors), computed with the
    vectorizers fitted on all training notes. (a) Each $H_0$ point is two pieces merging and each $H_1$ point a
    loop, at its birth and death. (b) Betti curves $beta(r)$ of $H_0$ and $H_1$. (c) Persistence landscapes
    $lambda_1$ to $lambda_3$ of $H_1$; $lambda_3 approx 0$ for this note. (d) Persistence image $rho$ of $H_1$
    on a 10 by 10 grid; the squares mark the loops. With summary statistics and note length, these make the
    277 topology features.],
) <fig-vectors>

*Autoencoders.* An autoencoder compresses its input $x$ into a short code $z = f(x)$ and rebuilds it as
$hat(x) = g(z)$, trained so that $hat(x)$ is close to $x$ @hinton2006reducing. A denoising autoencoder corrupts
the input during training, for example by dropping words, and still rebuilds the clean input, which forces the
code to capture structure instead of copying @vincent2008denoising. My model has two inputs, the TF-IDF vector
$x$ and the topology features $t$. Since TF-IDF weights are not a Gaussian quantity, I rebuild them as a word
distribution $p = x \/ sum_w x_w$ with a cross-entropy over the vocabulary, and the topology features with
squared error. A joint model adds a softmax head $h$ on $z$. With an L1 penalty that pushes $z$ toward sparse
codes, the loss is

$ cal(L) = -sum_w p_w log "softmax"(g_"text" (z))_w
  + lambda_"topo" norm(t - g_"topo" (z))^2
  + lambda_"cls" "CE"(y, h(z))
  + lambda_1 norm(z)_1. $ <eq-loss>

#cite(<moor2020topological>, form: "prose") add a topological loss on the code itself; I planned it as a stretch goal but
did not reach it.

= My work in detail <sec-work>

The autoencoder experiment's code (`Code/Autoencoder/`) and results are on the `autoencoder` branch of the group
repository. Following the professor's guidance, failed experiments are not merged into the group's code on
`main`, so it stays on that branch; the data preparation and the app are on `main`. A copy of all my code is in
`Alexander-Silberman_Individual-Project/Code`: `Autoencoder/` (the four scripts, their README and result
tables), `Results/results.csv` (my rows of the shared results table), the first version of `App/app.py`,
`DataPrep.py`, and the figure scripts `report_figures.py` and `topology_example.py`. The copied scripts import the group's `Evaluate.py` and
`Classical/ClassicalModel.py`, so they run from the group's `Code/` folder.

#figure(
  diagram,
  caption: [The topological autoencoder. Dashed parts are left out of the text-only models. The unsupervised
    mode trains only the two decoders, the encoder-only mode only the classifier head, and the joint mode all
    three.],
) <fig-model>

*Multi-label data preparation.* Most notes in the dataset are listed under several labels (Orthopedic and
Surgery, for example), and some labels are document types such as Discharge Summary. The first version of
`DataPrep.py` kept one label per note and dropped document types. I added an `all_labels` column that keeps
all 40 labels, which the group's multi-label models train on, and a new rule for the single label. Only labels
with at least 50 notes are candidates, checked before choosing, so a small label never takes a note from a big
one and leaves it unlabelled. Among a note's candidates the smaller, more specific class wins (Orthopedic over
Surgery). A label chosen for fewer than 50 notes is dropped and its notes relabelled, until every class has at
least 50. This labels 2,285 notes in 21 classes, up from 1,998 notes in 16, and grew the labelled test set from
400 to 458 notes; every result below uses the new split.

*Topology features* (`TopoFeatures.py`). I fit TF-IDF on 30-word windows of the training notes and reduced it
to a 100-dimensional topic space with a randomized SVD, as in latent semantic analysis
@deerwester1990lsa; no labels are used. Each note then becomes one of two clouds of unit vectors: `windows`,
one point per 30-word window with a new window every 10 words, so the note is a path through topic space and
an $H_1$ loop means it returns to an earlier topic @zhu2013persistent; or `words`, one point per word for its
100 highest-TF-IDF words, which shows how spread out its vocabulary is. GUDHI computes the Rips diagrams for
$H_0$ and $H_1$, and @eq-vectors turns them into 277 numbers: a 32-step Betti curve and 7 statistics for
$H_0$; a 10 by 10 persistence image, 3 landscapes of 32 steps, a Betti curve and 7 statistics for $H_1$; and
log word count, log point count and a flag for notes too short to have a loop. Instead of resampling notes to a
fixed number of points, I kept fixed-size windows and added log length as a feature; because the topology
still depends on length, a length-only model is the control for every topology result. GUDHI's default image
bandwidth of 1.0 spans the whole distance range of 0 to 2 and blurs the image into one blob, so I set it to
about one pixel. Features are cached, keyed by the notes and the source code.

*Signal check* (`TopoBaselines.py`). Before the autoencoder, I tested for any signal with linear models: log
word count alone (the control); the topology features alone in a logistic regression with balanced class
weights (B1); and Dania's word and character TF-IDF features plus $alpha$ times the standardized topology
features in a linear SVM with the team's $C = 0.3$ (B2), where $alpha = 0$ is the TF-IDF baseline B0.
Stratified 5-fold cross-validation on the 1,827 training notes chose $C$ and $alpha in {0, 0.01, 0.03, 0.1,
0.3}$ by macro-F1, and the test set was scored once.

*Autoencoder* (`TopoAutoencoder.py`). @fig-model shows the model; topology features are standardized and
clipped to $plus.minus 5$. I trained it in three modes: _unsupervised_ (reconstruction only, on all 1,885
training notes including 58 unlabelled ones, then a logistic regression on the frozen code), _joint_
(reconstruction plus cross-entropy) and _encoder only_ (cross-entropy, no decoders). Each mode ran on text
only, text with window topology and text with word topology, so comparing each topology input with text only
isolates what topology adds. A capacity test lowered $lambda_"topo"$ from 1 to 0.1 and to 0, to ask whether
rebuilding topology takes room in the code away from the text; in all there are 13 models. Training used Adam
with a learning rate of $10^(-3)$, batches of 64 and up to 300 epochs, with early stopping after 20 epochs
without improvement in validation reconstruction loss (unsupervised) or macro-F1 (joint, encoder). A stratified
15% validation split chose each model's settings in two stages: latent size {32, 64} by dropout {0.2, 0.5},
then weight decay $\{10^(-5), 10^(-4), 10^(-3)\}$ by L1 weight $lambda_1 in {0, 10^(-3), 10^(-2)}$, with the
logistic regression's $C in {0.1, 1, 10}$ chosen alongside. The chosen setting was retrained on all training
notes with 5 seeds; I report their mean and standard deviation and a 5-seed ensemble that averages their class
probabilities.

*Linear models in PyTorch* (`LinearModels.py`). To keep the work in PyTorch @paszke2019pytorch, I wrote
versions of scikit-learn's @pedregosa2011sklearn LogisticRegression, LinearSVC and StandardScaler that minimize
the same objectives with full-batch L-BFGS. On the B0 features they give exactly the same test predictions as
Dania's LinearSVC. The SVD also runs in PyTorch, so only TF-IDF, the splits, the metrics and GUDHI stay outside
it. The whole experiment takes about 80 minutes on an NVIDIA A10G GPU on AWS.

*Streamlit app* (`Code/App/app.py`). I built the first version of the demo app in Streamlit @streamlit (145
lines, pull request \#22). At startup it trains and caches Dania's rule-based, TF-IDF + LinearSVC and hybrid models, which takes
about 20 seconds, because at the time no script saved its trained models. The user pastes a note or picks a
random test note and sees the predicted specialty, whether it matches the true label, the top 5 scores as a
bar chart and the keywords found; a second tab shows each model's test scores. My teammates then added the
multi-label task, the RNNs and summary generation, and the app is now 404 lines.

= Results <sec-results>

Topology did not help. Its features carry a weak signal on their own, but adding them to TF-IDF or to an
autoencoder never raised the test score, and the best autoencoder (joint, text only: macro-F1 0.738,
$kappa$ 0.743) stayed below TF-IDF + LinearSVC (0.775, $kappa$ 0.782). All scores are on the 458 labelled test
notes; chance is about 0.05 macro-F1 and $kappa = 0$ with 21 classes. GPU arithmetic is not exactly
reproducible, and re-running the same models on other hardware moved scores by up to about 0.02, so smaller
differences are noise.

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, right, right),
    stroke: none,
    table.hline(),
    table.header([Model], [Macro-F1], [Cohen's $kappa$]),
    table.hline(stroke: 0.5pt),
    [Length only + logistic regression (control)], [0.036], [$-0.003$],
    [B1: window topology + logistic regression], [0.122], [0.081],
    [B1: word topology + logistic regression], [0.169], [0.121],
    [B0: TF-IDF + LinearSVC], [0.775], [0.782],
    table.hline(),
  ),
  caption: [Test scores of the signal check. B2 is not listed: cross-validation chose $alpha = 0$ for both point
    clouds, which makes it the same model as B0.],
) <tab-signal>

#figure(
  image("figures/alpha_sweep.svg", width: 92%),
  caption: [Cross-validated macro-F1 of B2 (TF-IDF + $alpha$ times topology, linear SVM) on the 1,827 training
    notes, by weight $alpha$ and point cloud. The dashed line is TF-IDF alone.],
) <fig-alpha>

*Signal check.* Topology alone beats both chance and note length (@tab-signal), so the shape of a note does
say something about its specialty, and the word cloud more than the window cloud. But both are far below
TF-IDF. Added to TF-IDF (@fig-alpha), small weights left the cross-validated score flat or slightly lower and
large weights hurt: at $alpha = 0.3$ it fell from 0.773 to 0.716 (windows) and 0.712 (words). No weight beat
TF-IDF alone.

#figure(
  image("figures/autoencoder_scores.svg", width: 100%),
  caption: [Test macro-F1 of the 13 autoencoders, mean and standard deviation over 5 seeds, one row per input.
    The dashed line is TF-IDF + LinearSVC; the dotted line carries the unsupervised text-only score down to
    the two capacity-test families.],
) <fig-ae>

#figure(
  text(9pt, table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right, right),
    stroke: none,
    table.hline(),
    table.header([Model], [Input], [Macro-F1], [$kappa$], [Ens. F1], [Ens. $kappa$], [Reg. gain]),
    table.hline(stroke: 0.5pt),
    [Unsupervised AE], [text], [0.638 ± 0.019], [0.643 ± 0.021], [0.654], [0.665], [+0.077],
    [], [\+ window topology], [0.458 ± 0.011], [0.469 ± 0.013], [0.490], [0.505], [0.000],
    [], [\+ word topology], [0.517 ± 0.012], [0.524 ± 0.015], [0.563], [0.573], [+0.077],
    [#h(0.6em) topology loss × 0.1], [\+ window topology], [0.586 ± 0.008], [0.592 ± 0.014], [0.610], [0.616],
      [+0.099],
    [], [\+ word topology], [0.610 ± 0.014], [0.615 ± 0.007], [0.654], [0.664], [+0.130],
    [#h(0.6em) topology not rebuilt], [\+ window topology], [0.616 ± 0.011], [0.627 ± 0.010], [0.652], [0.661],
      [+0.118],
    [], [\+ word topology], [0.601 ± 0.015], [0.612 ± 0.013], [0.617], [0.642], [+0.100],
    [Joint AE], [text], [0.738 ± 0.005], [0.743 ± 0.005], [0.754], [0.761], [+0.038],
    [], [\+ window topology], [0.720 ± 0.012], [0.727 ± 0.012], [0.746], [0.754], [+0.028],
    [], [\+ word topology], [0.712 ± 0.014], [0.718 ± 0.014], [0.742], [0.745], [+0.041],
    [Encoder only], [text], [0.732 ± 0.021], [0.733 ± 0.022], [0.748], [0.747], [+0.043],
    [], [\+ window topology], [0.730 ± 0.010], [0.736 ± 0.008], [0.748], [0.752], [+0.037],
    [], [\+ word topology], [0.729 ± 0.012], [0.734 ± 0.011], [0.748], [0.752], [+0.053],
    table.hline(),
  )),
  caption: [Test scores of the autoencoders: mean ± standard deviation over 5 seeds, the 5-seed ensemble
    (averaged class probabilities), and the macro-F1 gain from the regularization search over an earlier run
    with only dropout, a fixed weight decay of $10^(-5)$ and early stopping.],
) <tab-ae>

*Topology hurt the unsupervised autoencoder.* With text only it scored 0.638 macro-F1; window topology
dropped it to 0.458 and word topology to 0.517 (@fig-ae, @tab-ae).

*Rebuilding topology takes room in the code.* Lowering $lambda_"topo"$ to 0.1, or not rebuilding topology at
all, recovered most of the drop: for the word cloud it shrank from 0.121 to 0.028 and 0.037, for the window
cloud from 0.180 to 0.052 and 0.022. The window numbers overstate the recovery, because the full-weight window
model was the only one for which validation chose no L1 penalty, so part of its drop is weaker regularization.
Even as an input only, topology never helped.

*In the supervised models topology made no difference.* It moved the encoder-only model by $-0.002$ and
$-0.003$ macro-F1 and the joint model by $-0.018$ and $-0.026$, within or near the noise. An earlier run had
shown a +0.020 gain for the encoder with window topology; it vanished when I re-ran the models, so it was noise
as well.

*Regularization helped every model it changed.* Validation chose the strongest L1 penalty
($lambda_1 = 10^(-2)$) for 12 of the 13 models and raised weight decay to $10^(-4)$ only for the two joint
models with topology. Macro-F1 rose by 0.03 to 0.13, well above the noise; since $10^(-2)$ was the edge of the
grid, a stronger penalty might help more.

*No autoencoder beat TF-IDF + LinearSVC.* The best single model was the joint autoencoder on text, and its
5-seed ensemble reached 0.754 ($kappa$ 0.761), still 0.021 below. Squeezing 20,000 TF-IDF features into 32 or
64 numbers loses information that a linear classifier on the full features can use.

*Small validation splits mislead.* With 274 labelled notes, the validation split preferred word topology for
the joint model (0.798 against 0.791 for text only) and for the encoder-only model (0.816 against 0.800). On the
test set text only was as good or better in both, which is why I report 5 seeds against a measured noise level.

= Summary and conclusions

I tested whether the shape of a medical note helps classify its specialty. Persistent-homology features carry a
weak signal (0.17 macro-F1 at best on their own, against 0.04 for note length), but they never improved TF-IDF
or an autoencoder, and TF-IDF + LinearSVC stayed the best model at 0.775 macro-F1. Along the way I built the
multi-label data preparation that the group's multi-label models use and the first version of the group's
Streamlit app. The main lesson is that a negative result needs controls: a length-only model, a text-only twin
of every model, 5 seeds and a measured noise level are what turn "topology does not help" from a guess into a
finding, and one early +0.020 gain disappeared under them. I also learned that in a multi-input autoencoder
the loss weights decide what the code stores, that an L1 penalty on the code mattered more than any change of
inputs, and that with about 1,800 training notes a linear model on sparse features is hard to beat by
compressing them. With more time I would try L1 penalties above $10^(-2)$, add the topological loss of
#cite(<moor2020topological>, form: "prose"), build the point clouds from a pretrained transformer's sentence embeddings instead of
LSA, and focus on the classes TF-IDF handles worst (General Medicine, Office Notes, Pediatrics, Emergency Room
Reports, Surgery), where a note's structure might matter more than its words.

= Code from the internet

The course formula is $(c - m) / (c + a) times 100$ ($c$ lines copied from the internet, $m$ of them
modified, $a$ added). My code is 1,466 lines in 8 files: the four scripts in
`Code/Autoencoder/` (863 lines), the first version of `Code/App/app.py` (145), my additions to `Code/DataPrep.py`
(46), `report_figures.py` (178) and `topology_example.py` (234). The GUDHI calls follow its manual @gudhi and the app follows the style of the
course's demo app @jafari_nlp. Claude was used heavily in writing the code, however.

According to Prof. Jafari on 2026-12-07, he will calculate this number himself.

#bibliography("refs.bib", title: "References", style: "apa")
