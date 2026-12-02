# Autoencoder with persistent-homology features

Classifies a transcription into its medical specialty with an autoencoder whose input includes
topological features of the note, computed with persistent homology (GUDHI).

## Run order

Run `python DataPrep.py` in `Code/` first, then run each script from this folder:

| Script | What it does |
|---|---|
| `LinearModels.py` | Library (not run directly). PyTorch versions of scikit-learn's LogisticRegression, LinearSVC and StandardScaler. They minimise the same objectives, and on the B0 features they give the same test predictions as ClassicalModel's LinearSVC. |
| `TopoFeatures.py` | Library (not run directly). Turns each note into a point cloud, computes its persistence diagrams (H0, H1) with GUDHI and turns them into a fixed-length feature vector. Two point clouds: `windows` (overlapping 30-word windows, so a note is a path through topic space) and `words` (the note's 100 highest-TF-IDF words). Features are cached in `cache_topo/`. |
| `TopoBaselines.py` | Checks whether the topology features carry signal: topology alone, TF-IDF + topology, and a note-length-only control. Settings are chosen by 5-fold CV on the training notes; the test set is scored once. Writes `Results/topo_baselines_cv.csv` and adds test rows to `../Results/results.csv`. |
| `TopoAutoencoder.py` | Denoising autoencoder (PyTorch) over TF-IDF + topology features. Three modes: unsupervised (reconstruction only, then logistic regression on the latent code), joint (reconstruction + a softmax classifier head) and encoder-only (classifier head, no decoders). Each runs on text only, text + window topology and text + word topology. Three experiment groups: `main` (unsupervised and joint), `capacity` (unsupervised with the topology reconstruction loss down-weighted to 0.1 or switched off) and `encoder`. Regularization: input and hidden dropout, L2 weight decay, an L1 penalty on the latent code and early stopping. Settings are chosen on a 15% validation split in two stages (latent size and dropout, then weight decay and the L1 penalty), then retrained with 5 seeds. Writes `Results/autoencoder_<group>_*.csv` and adds the 5-seed ensembles to `../Results/results.csv`. Run all groups (about 80 minutes on an NVIDIA A10G GPU) or one with `--group main\|capacity\|encoder`; `--quick` runs a smoke test that writes nothing. |

Everything here runs in PyTorch except four pieces: TF-IDF, the train/validation splits, the scores (shared with
`../Evaluate.py`) and the persistence computation itself (GUDHI). TF-IDF and the splits stay in scikit-learn
because PyTorch has no text vectorizer and no stratified split. A GPU is used when one is available.

A topological loss on the autoencoder's latent space (Moor et al., 2020) is planned as a stretch goal.

## Findings

All scores are macro-F1 and Cohen's κ on the 458 labelled test notes. The reference is TF-IDF + LinearSVC at
**0.775 macro-F1, κ 0.782**. The numbers come from the PyTorch code in this folder, run on an NVIDIA A10G GPU.
GPU arithmetic isn't bit-for-bit reproducible: re-running the same models on other hardware moved scores by up
to about 0.02, so smaller differences are noise.

**Topology on its own carries a weak signal** (`TopoBaselines.py`). Topology features alone score 0.12
macro-F1 and κ 0.08 (window cloud), and 0.17 and κ 0.12 (word cloud). Note length alone scores 0.04 and
κ −0.003; chance is about 0.05 macro-F1 and κ 0. Adding topology to TF-IDF never beat TF-IDF alone in 5-fold
cross-validation (best: 0.773 macro-F1 and κ 0.779, against 0.773 and κ 0.782), so cross-validation chose not
to use it. The cross-validation scores are in `Results/topo_baselines_cv.csv`.

**The autoencoder experiment failed: topology made the unsupervised autoencoder worse** (`TopoAutoencoder.py`).
Values are mean ± std over 5 seeds. The last column is the macro-F1 change from adding the regularization
search, compared with the earlier run that had only dropout, a fixed weight decay of 1e-5 and early stopping.
The regularization each model was given is described below the table.

| Model | Input | Macro-F1 | Cohen's κ | Δ macro-F1 from regularization |
|---|---|---|---|---|
| TF-IDF + LinearSVC (reference) | text | 0.775 | 0.782 | |
| Unsupervised AE → LogReg | text | 0.638 ± 0.019 | 0.643 ± 0.021 | +0.077 |
| | text + window topology | 0.458 ± 0.011 | 0.469 ± 0.013 | 0.000 (no L1 chosen) |
| | text + word topology | 0.517 ± 0.012 | 0.524 ± 0.015 | +0.077 |
| Unsupervised AE → LogReg, topology loss ×0.1 | text + window topology | 0.586 ± 0.008 | 0.592 ± 0.014 | +0.099 |
| | text + word topology | 0.610 ± 0.014 | 0.615 ± 0.007 | +0.130 |
| Unsupervised AE → LogReg, topology not reconstructed | text + window topology | 0.616 ± 0.011 | 0.627 ± 0.010 | +0.118 |
| | text + word topology | 0.601 ± 0.015 | 0.612 ± 0.013 | +0.100 |
| Joint AE (reconstruction + classifier) | text | 0.738 ± 0.005 | 0.743 ± 0.005 | +0.038 |
| | text + window topology | 0.720 ± 0.012 | 0.727 ± 0.012 | +0.028 |
| | text + word topology | 0.712 ± 0.014 | 0.718 ± 0.014 | +0.041 |
| Encoder only (classifier, no decoders) | text | 0.732 ± 0.021 | 0.733 ± 0.022 | +0.043 |
| | text + window topology | 0.730 ± 0.010 | 0.736 ± 0.008 | +0.037 |
| | text + word topology | 0.729 ± 0.012 | 0.734 ± 0.011 | +0.053 |

- **Regularization helped every model it was applied to.** After choosing latent size and dropout, the
  validation split also chooses L2 weight decay (1e-5, 1e-4 or 1e-3) and an L1 penalty on the latent code
  (0, 1e-3 or 1e-2 times the mean of Σ|z| over notes). It picked the L1 penalty of 1e-2 for 12 of the 13 models.
  It raised weight decay only for the two joint autoencoders with topology, to 1e-4. Macro-F1 rose by 0.03 to
  0.13, well above the run-to-run noise of about 0.02. The one model that didn't change (unsupervised AE with
  window topology) kept its earlier setting, and its scores reproduced exactly. Because 1e-2 is the largest L1
  value tried, a stronger penalty might help more.
- **Capacity test.** Lowering the weight on topology reconstruction now recovers most of the drop. For the word
  cloud, the macro-F1 drop shrinks from 0.121 to 0.028 (×0.1) and 0.037 (not reconstructed); κ from 0.119 to
  0.028 and 0.031. For the window cloud, it shrinks from 0.180 to 0.052 and 0.022; κ from 0.174 to 0.051 and
  0.016. The window numbers overstate the recovery: the full-weight window model got no L1 penalty while the
  others did, so part of its 0.180 drop comes from missing regularization rather than topology. Reconstructing
  topology does use up part of the latent code. Topology still never helps, even when it is only an input.
- **Supervised models.** Topology gives no gain. With window topology, the encoder-only model moves by −0.002
  macro-F1 and the joint autoencoder by −0.018. With word topology, they move by −0.003 and −0.026. All four
  changes are within or near the noise. An earlier run had shown a +0.020 encoder gain for window topology; it
  didn't survive re-running, so it was noise.
- **Every autoencoder and encoder still scores below TF-IDF + LinearSVC.** The best is the joint autoencoder
  on text (0.738 macro-F1, κ 0.743; its 5-seed ensemble scores 0.754 and κ 0.761). Compressing 20,000 TF-IDF
  features into a 32–64-number code loses information that a linear classifier on the full features can use.

## References

- Adams, H., Emerson, T., Kirby, M., Neville, R., Peterson, C., Shipman, P., Chepushtanova, S., Hanson, E.,
  Motta, F., & Ziegelmeier, L. (2017). Persistence images: A stable vector representation of persistent
  homology. *Journal of Machine Learning Research, 18*(8), 1–35. https://jmlr.org/papers/v18/16-337.html
- Bubenik, P. (2015). Statistical topological data analysis using persistence landscapes. *Journal of
  Machine Learning Research, 16*, 77–102.
- Moor, M., Horn, M., Rieck, B., & Borgwardt, K. (2020). Topological autoencoders. In *Proceedings of the
  37th International Conference on Machine Learning* (PMLR Vol. 119, pp. 7045–7054).
  https://proceedings.mlr.press/v119/moor20a.html
- The GUDHI Project. *GUDHI User and Reference Manual*. GUDHI Editorial Board. https://gudhi.inria.fr/python/latest/
- Zhu, X. (2013). Persistent homology: An introduction and a new text representation for natural language
  processing. In *Proceedings of the 23rd International Joint Conference on Artificial Intelligence (IJCAI)*.
