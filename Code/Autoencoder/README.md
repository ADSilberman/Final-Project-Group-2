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
| `TopoAutoencoder.py` | Denoising autoencoder (PyTorch) over TF-IDF + topology features. Three modes: unsupervised (reconstruction only, then logistic regression on the latent code), joint (reconstruction + a softmax classifier head) and encoder-only (classifier head, no decoders). Each runs on text only, text + window topology and text + word topology. Three experiment groups: `main` (unsupervised and joint), `capacity` (unsupervised with the topology reconstruction loss down-weighted to 0.1 or switched off) and `encoder`. Settings are chosen on a 15% validation split, then retrained with 5 seeds. Writes `Results/autoencoder_<group>_*.csv` and adds the 5-seed ensembles to `../Results/results.csv`. Run all groups (about 35 minutes on a laptop RTX 4060 GPU) or one with `--group main\|capacity\|encoder`; `--quick` runs a smoke test that writes nothing. |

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
Values are mean ± std over 5 seeds.

| Model | Input | Macro-F1 | Cohen's κ |
|---|---|---|---|
| TF-IDF + LinearSVC (reference) | text | 0.775 | 0.782 |
| Unsupervised AE → LogReg | text | 0.561 ± 0.015 | 0.576 ± 0.012 |
| | text + window topology | 0.458 ± 0.011 | 0.469 ± 0.013 |
| | text + word topology | 0.440 ± 0.012 | 0.453 ± 0.012 |
| Unsupervised AE → LogReg, topology loss ×0.1 | text + window topology | 0.487 ± 0.019 | 0.501 ± 0.024 |
| | text + word topology | 0.480 ± 0.030 | 0.484 ± 0.028 |
| Unsupervised AE → LogReg, topology not reconstructed | text + window topology | 0.498 ± 0.011 | 0.504 ± 0.012 |
| | text + word topology | 0.501 ± 0.021 | 0.505 ± 0.024 |
| Joint AE (reconstruction + classifier) | text | 0.700 ± 0.013 | 0.704 ± 0.015 |
| | text + window topology | 0.692 ± 0.019 | 0.701 ± 0.019 |
| | text + word topology | 0.671 ± 0.016 | 0.678 ± 0.018 |
| Encoder only (classifier, no decoders) | text | 0.689 ± 0.015 | 0.696 ± 0.014 |
| | text + window topology | 0.693 ± 0.017 | 0.699 ± 0.014 |
| | text + word topology | 0.676 ± 0.014 | 0.677 ± 0.014 |

- **Capacity test.** Lowering the weight on topology reconstruction recovers a third to a half of the drop, and
  the pattern is the same for both point clouds and both metrics. For the window cloud, the macro-F1 drop shrinks
  from 0.103 to 0.063 (κ: 0.107 to 0.072). For the word cloud, it shrinks from 0.121 to 0.060 (κ: 0.123 to
  0.071). So reconstructing topology does use up part of the latent code. But topology still hurts the
  unsupervised autoencoder even when it is only an input and is never reconstructed.
- **Supervised models.** Topology gives no gain. With window topology, the encoder-only model moves by +0.004
  macro-F1 and the joint autoencoder by −0.008, both well within the noise. Word topology makes both slightly
  worse (−0.013 and −0.029). An earlier run had shown a +0.020 encoder gain for window topology; it didn't
  survive re-running, so it was noise.
- **Every autoencoder and encoder scores below TF-IDF + LinearSVC.** Compressing 20,000 TF-IDF features into a
  32–64-number code loses information that a linear classifier on the full features can use.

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
