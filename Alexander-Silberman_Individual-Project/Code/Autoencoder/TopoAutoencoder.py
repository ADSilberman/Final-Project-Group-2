import os
import sys
import copy
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(CODE_DIR)
from Evaluate import evaluate_classification
from TopoFeatures import topo_features
from TopoBaselines import TARGET
from LinearModels import LinearClassifier, Standardizer

'''
Step 3: autoencoder over TF-IDF + persistent-homology (topology) features, for specialty classification.
Run:  python TopoAutoencoder.py                    (all experiment groups, about 80 minutes on an A10G GPU)
      python TopoAutoencoder.py --group capacity   (one group: main, capacity or encoder)
      python TopoAutoencoder.py --quick            (smoke test: 1 setting, 1 seed, 5 epochs, writes nothing)

     TF-IDF (20k words) -> 512 -> 128 --+               +-> 512 -> TF-IDF reconstruction
                                        +-> z (latent) -+-> 64  -> topology reconstruction
  topology (277, optional) -> 64 -> 32 -+               +-> softmax over 21 specialties

Denoising: dropout on the TF-IDF input, and the whole topology input is zeroed for a random 20% of notes in
each batch, so the model cannot lean on one input alone. Other regularization: dropout after the first text
encoder layer, L2 weight decay (Adam) and an L1 penalty on the latent code z (mean over notes of sum |z|,
which pushes z towards sparse codes), plus early stopping. Reconstruction losses: TF-IDF as a multinomial
(cross-entropy between the note's TF-IDF weights, rescaled to sum to 1, and a softmax over the vocabulary);
topology as MSE on standardized features, weighted by lambda_topo.

Modes:
  unsup    reconstruction only, on all training notes (including unlabelled ones); then the encoder is frozen
           and a logistic regression (PyTorch, LinearModels.py) is trained on z   -> 'AE (...) + LogReg'
  joint    reconstruction + cross-entropy of the softmax head on labelled notes     -> 'Joint AE (...)'
  encoder  cross-entropy only: the encoder + softmax head, no decoders             -> 'Encoder (...)'
Experiment groups (text-only vs text + topology isolates what topology adds):
  main      unsup and joint, lambda_topo = 1, each on text / text + window topology / text + word topology
  capacity  unsup with lambda_topo = 0.1 and 0 (0 = topology goes into the encoder but is not reconstructed):
            does topology hurt the unsupervised AE because reconstructing it takes up the latent code?
  encoder   encoder-only on the same three inputs: does topology help without any reconstruction?

Model selection: a stratified 15% validation split of the training notes chooses the setting in two stages:
first latent size and dropout (GRID, with the weakest regularization), then weight decay and the L1 penalty on z
(REG_GRID) for the best of those; the LogReg C is chosen with each. Every run uses early stopping (unsup:
validation reconstruction loss; joint / encoder: validation macro-F1). The chosen setting is retrained on all
training notes for the early-stopped number of epochs, 5 seeds.
Test: per-seed scores go to Results/autoencoder_<group>_test.csv (mean +- std printed); the 5-seed ensemble
(averaged class probabilities) is scored with Evaluate.py, which adds one row per model to ../Results/results.csv.
The TF-IDF vocabulary and topology scaling are fit on all training notes (unsupervised, no labels).
Everything runs in PyTorch except TF-IDF, the validation split and the scores, which stay in scikit-learn.
'''

RANDOM_STATE = 42
VOCAB = 20000                     # TF-IDF word 1-2 grams
HIDDEN, TEXT_DIM = 512, 128       # text encoder / decoder widths
TOPO_HIDDEN, TOPO_DIM = 64, 32    # topology encoder / decoder widths
GRID = [{'latent': l, 'dropout': d} for l in (32, 64) for d in (0.2, 0.5)]
REG_GRID = [{'weight_decay': wd, 'l1_z': l1} for wd in (1e-5, 1e-4, 1e-3) for l1 in (0.0, 1e-3, 1e-2)]  # [0]: stage 1
LOGREG_C = [0.1, 1, 10]
TOPO_DROP = 0.2                   # share of notes whose topology input is zeroed in each batch
LAMBDA_CLS = 1.0
LR, BATCH = 1e-3, 64
MAX_EPOCHS, PATIENCE = 300, 20
VAL_SIZE = 0.15
N_SEEDS = 5
INPUTS = [None, 'windows', 'words']        # None = text only
GROUPS = {                                 # (mode, topology input, lambda_topo)
    'main': [(mode, topo, 1.0) for mode in ('unsup', 'joint') for topo in INPUTS],
    'capacity': [('unsup', topo, lam) for lam in (0.1, 0.0) for topo in INPUTS[1:]],
    'encoder': [('encoder', topo, 0.0) for topo in INPUTS],
}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

DATA_DIR = os.path.join(CODE_DIR, 'Data')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Results')


# ------------------------Data------------------------------------------
def read_data():
    '''All training notes (unlabelled ones too, for reconstruction) and the labelled test notes (same as B0).'''
    train = pd.read_csv(os.path.join(DATA_DIR, 'train.csv')).drop_duplicates(subset='transcription')
    test = pd.read_csv(os.path.join(DATA_DIR, 'test.csv')).dropna(subset=['medical_specialty']) \
        .drop_duplicates(subset='transcription')
    print(f'train notes: {len(train)} ({train["medical_specialty"].notna().sum()} labelled) | test notes: {len(test)}')
    return (train['transcription'].astype(str).tolist(), train['medical_specialty'],
            test['transcription'].astype(str).tolist(), test['medical_specialty'])


def build_inputs(texts, texts_te):
    '''Dense TF-IDF and standardized topology features, as float32 tensors on DEVICE.'''
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=VOCAB, sublinear_tf=True,
                            strip_accents='unicode')
    xt = torch.tensor(tfidf.fit_transform(texts).toarray(), dtype=torch.float32, device=DEVICE)
    xt_te = torch.tensor(tfidf.transform(texts_te).toarray(), dtype=torch.float32, device=DEVICE)
    xp, xp_te = {None: None}, {None: None}
    for cloud in INPUTS[1:]:
        Z, Z_te, _ = topo_features(cloud, texts, texts_te)
        scaler = Standardizer(clip=5, dtype=torch.float32).fit(Z)
        xp[cloud], xp_te[cloud] = scaler.transform(Z), scaler.transform(Z_te)
    return xt, xt_te, xp, xp_te


# ------------------------Model-----------------------------------------
class TopoAutoencoder(nn.Module):
    def __init__(self, n_text, n_topo, n_classes, latent, dropout):
        super().__init__()
        self.dropout = dropout
        self.text_enc = nn.Sequential(nn.Linear(n_text, HIDDEN), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(HIDDEN, TEXT_DIM), nn.ReLU())
        self.text_dec = nn.Sequential(nn.Linear(latent, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, n_text))
        self.topo_enc = self.topo_dec = None
        if n_topo:
            self.topo_enc = nn.Sequential(nn.Linear(n_topo, TOPO_HIDDEN), nn.ReLU(),
                                          nn.Linear(TOPO_HIDDEN, TOPO_DIM), nn.ReLU())
            self.topo_dec = nn.Sequential(nn.Linear(latent, TOPO_HIDDEN), nn.ReLU(), nn.Linear(TOPO_HIDDEN, n_topo))
        self.to_latent = nn.Linear(TEXT_DIM + (TOPO_DIM if n_topo else 0), latent)
        self.head = nn.Linear(latent, n_classes)

    def encode(self, xt, xp=None):
        parts = [self.text_enc(F.dropout(xt, self.dropout, self.training))]       # denoising: drop input words
        if self.topo_enc is not None:
            if self.training:                                                     # drop whole topology input
                xp = xp * (torch.rand(len(xp), 1, device=xp.device) >= TOPO_DROP)
            parts.append(self.topo_enc(xp))
        return self.to_latent(torch.cat(parts, dim=1))

    def forward(self, xt, xp=None):
        z = self.encode(xt, xp)
        topo_out = self.topo_dec(z) if self.topo_dec is not None else None
        return z, self.text_dec(z), topo_out, self.head(z)


def text_loss(logits, x):
    '''Multinomial reconstruction: cross-entropy between TF-IDF weights (rescaled to sum 1) and softmax(logits).'''
    p = x / x.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return -(p * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def recon_loss(text_out, topo_out, xt, xp, lambda_topo):
    loss = text_loss(text_out, xt)
    if topo_out is not None and lambda_topo > 0:
        loss = loss + lambda_topo * F.mse_loss(topo_out, xp)
    return loss


# ------------------------Training--------------------------------------
def validate(model, mode, lambda_topo, xt, xp, y):
    model.eval()
    with torch.no_grad():
        _, text_out, topo_out, logits = model(xt, xp)
        row = {'val_recon': recon_loss(text_out, topo_out, xt, xp, lambda_topo).item()}
        if mode != 'unsup':
            lab = y >= 0
            row['val_f1_macro'] = metrics.f1_score(y[lab].cpu().numpy(), logits[lab].argmax(1).cpu().numpy(),
                                                   average='macro', zero_division=0)
    return row


def train_model(mode, lambda_topo, cfg, seed, xt, xp, y, n_classes, val=None, epochs=None):
    '''Train one model with setting cfg (latent, dropout, weight_decay, l1_z). With val=(xt, xp, y): early
    stopping, returns the best epoch's weights. Without val: trains exactly `epochs` epochs (final runs).'''
    if mode == 'encoder':                     # no reconstruction, so unlabelled notes have nothing to teach
        keep = y >= 0
        xt, xp, y = xt[keep], None if xp is None else xp[keep], y[keep]
    torch.manual_seed(seed)
    model = TopoAutoencoder(xt.shape[1], 0 if xp is None else xp.shape[1], n_classes,
                            cfg['latent'], cfg['dropout']).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=cfg['weight_decay'])
    gen = torch.Generator().manual_seed(seed)
    best_score, best_state, best_epoch, history, waited = None, None, epochs, [], 0

    for epoch in range(1, (epochs or MAX_EPOCHS) + 1):
        model.train()
        order, total = torch.randperm(len(xt), generator=gen).to(DEVICE), 0.0
        for start in range(0, len(order), BATCH):
            b = order[start:start + BATCH]
            xp_b = None if xp is None else xp[b]
            z, text_out, topo_out, logits = model(xt[b], xp_b)
            loss = 0.0 if mode == 'encoder' else recon_loss(text_out, topo_out, xt[b], xp_b, lambda_topo)
            lab = y[b] >= 0
            if mode != 'unsup' and lab.any():
                loss = loss + LAMBDA_CLS * F.cross_entropy(logits[lab], y[b][lab])
            if cfg['l1_z'] > 0:
                loss = loss + cfg['l1_z'] * z.abs().sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        row = {'epoch': epoch, 'train_loss': total / len(xt)}

        if val is not None:
            row.update(validate(model, mode, lambda_topo, *val))
            score = -row['val_recon'] if mode == 'unsup' else row['val_f1_macro']
            if best_score is None or score > best_score:
                best_score, best_epoch, waited = score, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                waited += 1
                if waited >= PATIENCE:
                    history.append(row)
                    break
        history.append(row)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, history


def encode(model, xt, xp):
    with torch.no_grad():
        return model.encode(xt, xp)


def head_proba(model, xt, xp):
    with torch.no_grad():
        return F.softmax(model(xt, xp)[3], dim=1).cpu().numpy()


def logreg(C):
    return LinearClassifier('multinomial', C, scaler=Standardizer())


def variant_name(mode, topo, lambda_topo):
    inputs = 'text' if topo is None else f'text + topology {topo}'
    if mode == 'unsup' and topo is not None and lambda_topo != 1:
        inputs += ', topology not reconstructed' if lambda_topo == 0 else f', topology loss x{lambda_topo}'
    return {'unsup': f'AE ({inputs}) + LogReg', 'joint': f'Joint AE ({inputs})', 'encoder': f'Encoder ({inputs})'}[mode]


# ------------------------Experiment------------------------------------
def select(mode, topo, lambda_topo, tr, va, xt, xp, y, n_classes, curves):
    '''Choose the setting on the validation split in two stages: every GRID setting with REG_GRID[0], then the
    rest of REG_GRID with the best latent size and dropout. Returns all rows and the best one (with epochs, C).'''
    rows = []
    y_np = y.cpu().numpy()
    xp_tr, xp_va = (None, None) if xp is None else (xp[tr], xp[va])

    def best_row():
        return max(rows, key=lambda r: r['val_f1_macro'])

    def run(cfg):
        t, n_before = time.perf_counter(), len(rows)
        model, best_epoch, hist = train_model(mode, lambda_topo, cfg, RANDOM_STATE, xt[tr], xp_tr, y[tr],
                                              n_classes, val=(xt[va], xp_va, y[va]))
        for h in hist:
            curves.append({'model': variant_name(mode, topo, lambda_topo), **cfg, **h})
        if mode == 'unsup':
            lab_tr, lab_va = tr[y_np[tr] >= 0], va[y_np[va] >= 0]
            z_tr, z_va = encode(model, xt[lab_tr], None if xp is None else xp[lab_tr]), \
                encode(model, xt[lab_va], None if xp is None else xp[lab_va])
            for C in LOGREG_C:
                pred = logreg(C).fit(z_tr, y_np[lab_tr]).predict(z_va)
                rows.append({**cfg, 'C': C, 'epochs': best_epoch,
                             'val_f1_macro': metrics.f1_score(y_np[lab_va], pred, average='macro', zero_division=0)})
        else:
            rows.append({**cfg, 'C': None, 'epochs': best_epoch, 'val_f1_macro': hist[best_epoch - 1]['val_f1_macro']})
        print(f'  {cfg}: best epoch {best_epoch}, val macro-F1 '
              f'{max(r["val_f1_macro"] for r in rows[n_before:]):.3f} ({time.perf_counter() - t:.0f}s)')

    for cfg in GRID:                                          # stage 1: latent size and dropout
        run({**cfg, **REG_GRID[0]})
    size = {k: best_row()[k] for k in ('latent', 'dropout')}
    for reg in REG_GRID[1:]:                                  # stage 2: weight decay and L1 on z
        run({**size, **reg})
    return rows, best_row()


def final_runs(mode, lambda_topo, cfg, xt, xp, y, xt_te, xp_te, n_classes):
    '''Retrain the chosen setting on all training notes with N_SEEDS seeds; return test probabilities per seed.'''
    y_np = y.cpu().numpy()
    lab = y_np >= 0
    probas = []
    for seed in range(N_SEEDS):
        model, _, _ = train_model(mode, lambda_topo, cfg, RANDOM_STATE + seed, xt, xp, y, n_classes,
                                  epochs=cfg['epochs'])
        if mode == 'unsup':
            z = encode(model, xt[lab], None if xp is None else xp[lab])
            clf = logreg(cfg['C']).fit(z, y_np[lab])
            probas.append(clf.predict_proba(encode(model, xt_te, xp_te)))
        else:
            probas.append(head_proba(model, xt_te, xp_te))
    return probas


def main(groups, quick=False):
    global GRID, REG_GRID, N_SEEDS, MAX_EPOCHS
    if quick:                                     # the strongest regularization exercises the stage-2 path
        GRID, REG_GRID, N_SEEDS, MAX_EPOCHS = GRID[:1], [REG_GRID[0], REG_GRID[-1]], 1, 5
    print(f'device: {DEVICE}')
    texts, labels, texts_te, labels_te = read_data()
    classes = np.array(sorted(labels.dropna().unique()))
    code = {c: i for i, c in enumerate(classes)}
    y = labels.map(code).fillna(-1).astype(int).to_numpy()            # -1 = unlabelled
    y_te = labels_te.to_numpy()

    xt, xt_te, xp, xp_te = build_inputs(texts, texts_te)
    y_t = torch.tensor(y, device=DEVICE)                              # copies: pandas 3 arrays are read-only
    strata = labels.fillna('NO_LABEL')
    tr, va = train_test_split(np.arange(len(texts)), test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=strata)

    for group in groups:
        print(f'\n########## group: {group} ##########')
        val_rows, test_rows, curves, ensembles = [], [], [], {}
        for mode, topo, lam in GROUPS[group]:
            name = variant_name(mode, topo, lam)
            print(f'\n=== {name} ===')
            rows, best = select(mode, topo, lam, tr, va, xt, xp[topo], y_t, len(classes), curves)
            val_rows += [{'model': name, **r} for r in rows]
            print(f'  chosen: {best}')
            probas = final_runs(mode, lam, best, xt, xp[topo], y_t, xt_te, xp_te[topo], len(classes))
            for seed, p in enumerate(probas):
                pred = classes[p.argmax(1)]
                test_rows.append({'model': name, 'seed': seed, 'accuracy': metrics.accuracy_score(y_te, pred),
                                  'f1_macro': metrics.f1_score(y_te, pred, average='macro', zero_division=0),
                                  'cohen_kappa': metrics.cohen_kappa_score(y_te, pred)})
            ensembles[name] = classes[np.mean(probas, axis=0).argmax(1)]

        test = pd.DataFrame(test_rows)
        summary = test.groupby('model', sort=False)[['accuracy', 'f1_macro', 'cohen_kappa']].agg(['mean', 'std'])
        print(f'\n===== {group}: test set, per-seed mean and std =====')
        print(summary.round(3).to_string())
        per_class = pd.DataFrame({name: dict(zip(TARGET, metrics.f1_score(y_te, pred, labels=TARGET, average=None,
                                                                          zero_division=0)))
                                  for name, pred in ensembles.items()}).T
        print(f'\n{group}: per-class test F1 of the {N_SEEDS}-seed ensembles (target classes):')
        print(per_class.round(3).to_string())
        if quick:
            print('\n--quick: nothing written')
            continue

        os.makedirs(OUT_DIR, exist_ok=True)
        pd.DataFrame(val_rows).to_csv(os.path.join(OUT_DIR, f'autoencoder_{group}_val.csv'), index=False)
        pd.DataFrame(curves).to_csv(os.path.join(OUT_DIR, f'autoencoder_{group}_curves.csv'), index=False)
        test.to_csv(os.path.join(OUT_DIR, f'autoencoder_{group}_test.csv'), index=False)
        for name, pred in ensembles.items():
            evaluate_classification(y_te, pred, model_name=f'{name} ({N_SEEDS}-seed ensemble)', task='specialty',
                                    show_report=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=['all', *GROUPS], default='all', help='experiment group to run')
    parser.add_argument('--quick', action='store_true', help='smoke test: 1 setting, 1 seed, 5 epochs, no files')
    args = parser.parse_args()
    main(list(GROUPS) if args.group == 'all' else [args.group], args.quick)
