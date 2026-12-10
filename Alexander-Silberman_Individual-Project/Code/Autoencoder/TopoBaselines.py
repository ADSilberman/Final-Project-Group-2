import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(CODE_DIR)
from Classical.ClassicalModel import read_data, make_vectorizer     # same data and TF-IDF features as B0
from Evaluate import evaluate_classification
from TopoFeatures import topo_features, LENGTH_COLUMNS
from LinearModels import LinearClassifier, Standardizer

'''
Step 2 of the autoencoder plan: is there specialty signal in persistent homology, beyond note length?
Run:  python TopoBaselines.py          (about 15 minutes on a laptop GPU; topology features are cached in cache_topo/)

For each point cloud (windows, words; see TopoFeatures.py):
  B1  topology features alone            -> standardize + logistic regression
  B2  TF-IDF (ClassicalModel's word+char features) + alpha * standardized topology -> linear SVM (C=0.3)
      alpha = 0 is the B0 baseline (TF-IDF only)
Control: length only (log word count) -> logistic regression. Topology adds signal only if B1 beats it.
The classifiers are PyTorch versions of scikit-learn's LogisticRegression and LinearSVC (LinearModels.py) with
the same objectives; on the B0 features they give the same test predictions as ClassicalModel's LinearSVC.

C and alpha are chosen by 5-fold CV on the training notes (macro-F1); the test set is scored once, at the end,
through Evaluate.py (rows added to Results/results.csv). TopoFeatures' fit is unsupervised (LSA, diagram
ranges) and sees all training notes, including each CV validation fold; no labels are used there.
'''

CLOUDS = ['windows', 'words']
ALPHAS = [0, 0.01, 0.03, 0.1, 0.3]       # weight of the topology block next to TF-IDF
LOGREG_C = [0.01, 0.1, 1]
SVC_C = 0.3                              # team baseline setting (ClassicalModel)
N_FOLDS = 5
RANDOM_STATE = 42
# classes TF-IDF does worst on / that are document types or catch-alls: where topology could help
TARGET = ['General Medicine', 'Surgery', 'Office Notes', 'Emergency Room Reports', 'Discharge Summary',
          'SOAP / Chart / Progress Notes']
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Results')


def logreg(C):
    return LinearClassifier('multinomial', C, class_weight='balanced', scaler=Standardizer(clip=5))


def linear_svm():
    return LinearClassifier('squared_hinge', SVC_C)


def with_topo(T, Z, scaler, alpha):
    return hstack([T, csr_matrix(alpha * scaler.transform(Z).cpu().numpy())]).tocsr()


def scores(y, pred):
    f1 = metrics.f1_score(y, pred, labels=TARGET, average=None, zero_division=0)
    return {'accuracy': metrics.accuracy_score(y, pred),
            'f1_macro': metrics.f1_score(y, pred, average='macro', zero_division=0),
            'cohen_kappa': metrics.cohen_kappa_score(y, pred),
            **{f'F1 {c}': s for c, s in zip(TARGET, f1)}}


# ----------------------------- cross-validation -----------------------------
def cv_logreg(X, y, folds, C):
    pred = np.empty(len(y), dtype=object)
    for tr, va in folds:
        pred[va] = logreg(C).fit(X[tr], y[tr]).predict(X[va])
    return pred


def cv_tfidf_topo(texts, topo, y, folds):
    '''Out-of-fold linear-SVM predictions for TF-IDF + alpha * topology, every cloud and alpha.
    The TF-IDF vectorizer is fit once per fold and shared by all settings.'''
    preds = {}
    for k, (tr, va) in enumerate(folds):
        t = time.perf_counter()
        vec = make_vectorizer(use_rules=False)
        T_tr, T_va = vec.fit_transform(texts[tr]), vec.transform(texts[va])
        for cloud, Z in topo.items():
            scaler = Standardizer(clip=5).fit(Z[tr])
            for a in ALPHAS:
                if a == 0 and cloud != CLOUDS[0]:
                    continue                                   # alpha 0 = B0, the same for every cloud
                key = ('B0', 0) if a == 0 else (cloud, a)
                X_tr, X_va = (T_tr, T_va) if a == 0 else (with_topo(T_tr, Z[tr], scaler, a),
                                                          with_topo(T_va, Z[va], scaler, a))
                model = linear_svm().fit(X_tr, y[tr])
                preds.setdefault(key, np.empty(len(y), dtype=object))[va] = model.predict(X_va)
        print(f'  TF-IDF + topology fold {k + 1}/{len(folds)} done ({time.perf_counter() - t:.0f}s)')
    return preds


def main():
    train_df, test_df = read_data()
    texts, y = train_df['transcription'].to_numpy(), train_df['medical_specialty'].to_numpy()
    texts_te, y_te = test_df['transcription'].to_numpy(), test_df['medical_specialty'].to_numpy()

    topo, topo_te = {}, {}
    for cloud in CLOUDS:
        t = time.perf_counter()
        topo[cloud], topo_te[cloud], names = topo_features(cloud, texts, texts_te)
        print(f'topology features ({cloud}): {topo[cloud].shape[1]} columns, {time.perf_counter() - t:.0f}s')
    length_col = list(names).index(LENGTH_COLUMNS[0])           # log word count, same in both clouds
    L, L_te = topo[CLOUDS[0]][:, [length_col]], topo_te[CLOUDS[0]][:, [length_col]]

    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(texts, y))
    rows, chosen = [], {}

    # length-only control and B1 (topology only)
    rows.append({'model': 'Length only + LogReg', **scores(y, cv_logreg(L, y, folds, C=1))})
    for cloud in CLOUDS:
        best = None
        for C in LOGREG_C:
            s = scores(y, cv_logreg(topo[cloud], y, folds, C))
            rows.append({'model': f'B1 Topology ({cloud}) + LogReg, C={C}', **s})
            if best is None or s['f1_macro'] > best[1]:
                best = (C, s['f1_macro'])
        chosen[('B1', cloud)] = best[0]

    # B0 and B2 (TF-IDF + topology)
    print('cross-validating TF-IDF + topology ...')
    preds = cv_tfidf_topo(texts, topo, y, folds)
    rows.append({'model': 'B0 TF-IDF + linear SVM', **scores(y, preds[('B0', 0)])})
    for cloud in CLOUDS:
        best = (0, scores(y, preds[('B0', 0)])['f1_macro'])
        for a in ALPHAS[1:]:
            s = scores(y, preds[(cloud, a)])
            rows.append({'model': f'B2 TF-IDF + Topology ({cloud}), alpha={a}', **s})
            if s['f1_macro'] > best[1]:
                best = (a, s['f1_macro'])
        chosen[('B2', cloud)] = best[0]

    cv = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    cv.to_csv(os.path.join(OUT_DIR, 'topo_baselines_cv.csv'), index=False)
    print(f'\n===== {N_FOLDS}-fold CV on training notes (n={len(y)}) =====')
    print(cv.round(3).to_string(index=False))
    print('chosen:', chosen)

    # ----------------------------- test set, scored once -----------------------------
    print('\n===== test set =====')
    test_preds = {}
    test_preds['Length only + LogReg'] = logreg(1).fit(L, y).predict(L_te)
    for cloud in CLOUDS:
        test_preds[f'Topology ({cloud}) + LogReg'] = logreg(chosen[('B1', cloud)]).fit(topo[cloud], y) \
            .predict(topo_te[cloud])

    vec = make_vectorizer(use_rules=False)
    T, T_te = vec.fit_transform(texts), vec.transform(texts_te)
    b0 = linear_svm().fit(T, y).predict(T_te)     # already in results.csv (as ClassicalModel's LinearSVC)
    for cloud in CLOUDS:
        a = chosen[('B2', cloud)]
        if a == 0:
            print(f'TF-IDF + Topology ({cloud}): CV chose alpha=0 (no topology), so no test row')
            continue
        scaler = Standardizer(clip=5).fit(topo[cloud])
        model = linear_svm().fit(with_topo(T, topo[cloud], scaler, a), y)
        test_preds[f'TF-IDF + Topology ({cloud}, alpha={a}) + linear SVM'] = \
            model.predict(with_topo(T_te, topo_te[cloud], scaler, a))

    for name, pred in test_preds.items():
        evaluate_classification(y_te, pred, model_name=name, task='specialty', show_report=False)

    per_class = pd.DataFrame({name: scores(y_te, p) for name, p in
                              {'B0 TF-IDF + linear SVM': b0, **test_preds}.items()}).T
    print('\ntest scores incl. per-class F1 on the target classes:')
    print(per_class.round(3).to_string())


if __name__ == '__main__':
    main()
