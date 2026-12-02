import os
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from gudhi.sklearn import RipsPersistence
from gudhi.representations import DiagramSelector, PersistenceImage, Landscape, BettiCurve
from LinearModels import to_tensor

'''
Persistent-homology (topology) features for medical transcriptions, computed with GUDHI.

Each note becomes a point cloud in a 100-dim LSA space (TF-IDF + truncated SVD, fit on training text only),
in one of two ways:
  cloud='windows'  30-word windows every 10 words, one point per window, so a note is a path through
                   topic space (idea from Zhu, 2013). H1 loops = the note coming back to an earlier topic;
                   H0 = how far apart its topics are.
  cloud='words'    the note's 100 highest TF-IDF words, one point per word (its LSA term vector), so the
                   cloud is the spread of the note's vocabulary.
Distances are cosine (Euclidean between unit vectors, so 0..2). GUDHI computes Vietoris-Rips persistence for
H0 and H1, and gudhi.representations turns each diagram into a fixed-length vector:
  H0: Betti curve + summary stats    (every H0 bar is born at 0, so only the deaths carry information)
  H1: persistence image (weighted by persistence) + persistence landscapes + Betti curve + summary stats
plus log(word count), log(number of points) and a flag for notes with too few points to have a shape.
Length is a feature on purpose: the topology features still depend on it (more points -> shorter H0 bars,
more H1 bars), so compare against a length-only model to see what topology adds.
The SVD and the normalization run in PyTorch (torch.svd_lowrank, a randomized SVD like scikit-learn's
TruncatedSVD); TF-IDF stays in scikit-learn, which PyTorch has no equivalent for.

Fit on training texts, then transform any texts; every step of fit() is unsupervised (no labels):
    topo = TopoFeatures(cloud='windows')
    X_train = topo.fit_transform(train_texts)
    X_test = topo.transform(test_texts)
or the cached helper  X_train, X_test, names = topo_features('windows', train_texts, test_texts)

References: see README.md in this folder (Zhu 2013; Adams et al. 2017; Bubenik 2015; GUDHI).
'''

RANDOM_STATE = 42
WINDOW, STRIDE = 30, 10      # words per window, words between window starts   (cloud='windows')
N_WORDS = 100                # highest-TF-IDF words per note                     (cloud='words')
SVD_DIM = 100                # LSA dimensions
SVD_OVERSAMPLE, SVD_ITER = 10, 5   # randomized SVD settings (scikit-learn TruncatedSVD's defaults)
MIN_POINTS = 4               # fewer points cannot form a loop -> 'too_short' flag
RESOLUTION = 32              # samples per Betti curve / landscape
N_LANDSCAPES = 3
IMAGE_RES = 10               # persistence image is IMAGE_RES x IMAGE_RES

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache_topo')


def persistence_weight(point):
    '''Persistence-image weight. GUDHI passes (birth, persistence), so long-lived loops count more than noise.
    Module-level (not a lambda) so a fitted TopoFeatures can be pickled.'''
    return point[1]


def split_windows(text, width=WINDOW, stride=STRIDE):
    '''Overlapping word windows covering the whole note (the last one ends at the last word).'''
    words = text.split()
    if len(words) <= width:
        return [' '.join(words)]
    starts = list(range(0, len(words) - width + 1, stride))
    if starts[-1] != len(words) - width:
        starts.append(len(words) - width)
    return [' '.join(words[s:s + width]) for s in starts]


def diagram_stats(diagram):
    '''count, total / max / mean persistence, mean birth, mean death, persistence entropy.'''
    if len(diagram) == 0:
        return np.zeros(7)
    pers = diagram[:, 1] - diagram[:, 0]
    p = pers[pers > 0] / pers.sum() if pers.sum() > 0 else np.array([])
    entropy = -(p * np.log(p)).sum() if len(p) else 0.0
    return np.array([len(diagram), pers.sum(), pers.max(), pers.mean(),
                     diagram[:, 0].mean(), diagram[:, 1].mean(), entropy])


STAT_NAMES = ['count', 'total_pers', 'max_pers', 'mean_pers', 'mean_birth', 'mean_death', 'entropy']
LENGTH_COLUMNS = ['log_words', 'log_points', 'too_short']


class TopoFeatures:
    def __init__(self, cloud='windows', n_jobs=4):
        if cloud not in ('windows', 'words'):
            raise ValueError(f"cloud must be 'windows' or 'words', not {cloud!r}")
        self.cloud = cloud
        self.n_jobs = n_jobs

    # ----------------------------- point clouds -----------------------------
    def lsa(self, texts):
        '''TF-IDF -> LSA space (sparse x dense product in PyTorch), then unit length.'''
        X = to_tensor(self.tfidf_.transform(texts), torch.float64, 'cpu')
        return F.normalize(torch.sparse.mm(X, self.components_), dim=1).numpy()

    def point_clouds(self, texts):
        '''One (n_points, SVD_DIM) array of unit vectors per note.'''
        if self.cloud == 'windows':
            windows = [split_windows(t) for t in texts]
            points = self.lsa([w for ws in windows for w in ws])
            bounds = np.cumsum([0] + [len(ws) for ws in windows])
            clouds = [points[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        else:
            weights = self.tfidf_.transform(texts).tocsr()
            clouds = []
            for i in range(weights.shape[0]):
                row = weights.getrow(i)
                top = row.indices[np.argsort(row.data)[::-1][:N_WORDS]]
                clouds.append(self.term_vectors_[top])
        # drop points with no vocabulary words (zero vectors); keep one zero point so Rips still runs
        clouds = [c[np.linalg.norm(c, axis=1) > 0] for c in clouds]
        return [c if len(c) else np.zeros((1, SVD_DIM)) for c in clouds]

    def diagrams(self, clouds):
        '''[(H0 finite bars, H1 bars)] per note, from GUDHI's Vietoris-Rips persistence.'''
        out = RipsPersistence(homology_dimensions=[0, 1], n_jobs=self.n_jobs).fit_transform(clouds)
        finite = DiagramSelector(use=True, point_type='finite')
        h0 = finite.fit_transform([d[0] for d in out])        # drops the one infinite H0 bar
        h1 = finite.fit_transform([d[1] for d in out])
        return h0, h1

    # ----------------------------- fit / transform -----------------------------
    def fit(self, texts):
        self.fit_transform(texts)
        return self

    def fit_transform(self, texts):
        texts = [str(t) for t in texts]
        windows = [w for t in texts for w in split_windows(t)]
        self.tfidf_ = TfidfVectorizer(token_pattern=r'(?u)\b[a-zA-Z]{2,}\b', stop_words='english',
                                      sublinear_tf=True, min_df=3).fit(windows)
        A = to_tensor(self.tfidf_.transform(windows), torch.float64, 'cpu')
        with torch.random.fork_rng(devices=[]):            # seeded without touching the caller's RNG
            torch.manual_seed(RANDOM_STATE)
            _, S, V = torch.svd_lowrank(A, q=SVD_DIM + SVD_OVERSAMPLE, niter=SVD_ITER)
        self.components_, self.singular_values_ = V[:, :SVD_DIM], S[:SVD_DIM]
        self.term_vectors_ = F.normalize(self.components_ * self.singular_values_, dim=1).numpy()  # row per word

        clouds = self.point_clouds(texts)
        h0, h1 = self.diagrams(clouds)
        self.h0_betti_ = BettiCurve(resolution=RESOLUTION).fit(h0)
        self.h1_landscape_ = Landscape(num_landscapes=N_LANDSCAPES, resolution=RESOLUTION).fit(h1)
        self.h1_betti_ = BettiCurve(resolution=RESOLUTION).fit(h1)
        self.h1_image_ = PersistenceImage(weight=persistence_weight, resolution=[IMAGE_RES, IMAGE_RES]).fit(h1)
        lo, hi = self.h1_image_.im_range_fixed_[2:4]
        self.h1_image_.bandwidth = (hi - lo) / IMAGE_RES      # ~1 pixel; GUDHI's default of 1.0 spans all of 0..2
        return self._vectorize(texts, clouds, h0, h1)

    def transform(self, texts):
        texts = [str(t) for t in texts]
        clouds = self.point_clouds(texts)
        h0, h1 = self.diagrams(clouds)
        return self._vectorize(texts, clouds, h0, h1)

    def _vectorize(self, texts, clouds, h0, h1):
        n_points = np.array([len(c) for c in clouds])
        n_words = np.array([len(t.split()) for t in texts])
        blocks = [
            self.h0_betti_.transform(h0),
            np.array([diagram_stats(d) for d in h0]),
            self.h1_image_.transform(h1),
            self.h1_landscape_.transform(h1),
            self.h1_betti_.transform(h1),
            np.array([diagram_stats(d) for d in h1]),
            np.column_stack([np.log1p(n_words), np.log1p(n_points), n_points < MIN_POINTS]),
        ]
        return np.hstack(blocks).astype(np.float32)

    def feature_names(self):
        names = ([f'h0_betti_{i}' for i in range(RESOLUTION)] + [f'h0_{s}' for s in STAT_NAMES]
                 + [f'h1_image_{i}' for i in range(IMAGE_RES ** 2)]
                 + [f'h1_landscape{k}_{i}' for k in range(N_LANDSCAPES) for i in range(RESOLUTION)]
                 + [f'h1_betti_{i}' for i in range(RESOLUTION)] + [f'h1_{s}' for s in STAT_NAMES]
                 + LENGTH_COLUMNS)
        return np.array(names)


def topo_features(cloud, train_texts, test_texts, n_jobs=4):
    '''Fit TopoFeatures on train_texts and return (X_train, X_test, feature_names).
    Cached in cache_topo/; the key covers the texts and this file's source, so any code change recomputes.'''
    train_texts, test_texts = [str(t) for t in train_texts], [str(t) for t in test_texts]
    with open(os.path.abspath(__file__), 'rb') as f:
        source = f.read()
    h = hashlib.sha1(source + cloud.encode())
    for t in train_texts + ['\0TEST\0'] + test_texts:
        h.update(t.encode() + b'\0')
    path = os.path.join(CACHE_DIR, f'{cloud}_{h.hexdigest()[:12]}.npz')
    if os.path.exists(path):
        z = np.load(path)
        return z['train'], z['test'], z['names']

    topo = TopoFeatures(cloud=cloud, n_jobs=n_jobs)
    X_train = topo.fit_transform(train_texts)
    X_test = topo.transform(test_texts)
    names = topo.feature_names()
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(path, train=X_train, test=X_test, names=names)
    return X_train, X_test, names
