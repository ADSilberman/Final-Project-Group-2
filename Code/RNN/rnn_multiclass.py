# ------------------------Libraries------------------------------------
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (f1_score, accuracy_score, cohen_kappa_score, classification_report,
                             precision_score, recall_score)
#from sklearn.feature_extraction.text import TfidfVectorizer
#from sklearn.linear_model import LogisticRegression

#the shared evaluation file lives one folder up (Code/Evaluate.py)
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(CODE_DIR, 'Models')
sys.path.append(CODE_DIR)
from Evaluate import evaluate_classification

#reusing everything that is the same as the multi-label code
from rnn_classifier import (DATA_DIR, SEED, LR, BATCH_SIZE, EPOCHS,
                            set_seed, build_vocab, encode, make_batch,
                            GRUClassifier, LSTMClassifier)

# ----------------------------------------------------------------------
# Task: MULTI-CLASS specialty classification. Each note gets exactly ONE label (medical_specialty),
# the same notes and 21 classes as Classical/ClassicalModel.py, so the scores are comparable.
# Same network as the multi-label script, but softmax + CrossEntropyLoss, and the prediction is
# the single most likely class. Scored like Dania's multi-class model (accuracy, macro F1, Kappa).
# ----------------------------------------------------------------------

# ------------------------Settings--------------------------------------
SAVE_RESULTS = False            #only True if final run to add to results.csv. or keep False while running experiments.
SAVE_MODELS = False             #True = also save the trained models for the Streamlit app (Code/Models/)
#MODELS = ['GRU', 'LSTM']       #each one gets a full training run and is compared at the end
MC_DROPOUT = 0.5                #dropout for this file only
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
PATIENCE_MC = 8
MC_MAX_LEN = 400
#SEEDS = [42]                  #trial and run more seeds later
MODELS = ['GRU', 'LSTM']
SEEDS = [42, 43, 44, 45, 46]
TOKEN_DROPOUT = 0
CLASS_WEIGHT_POWER = 1.0
USE_SCHEDULER = False
#HYBRID_WEIGHT = 0.5
MC_MIN_FREQ = 3
# ------------------------Data------------------------------------------
def read_data():
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))

    #labelled notes only, one row per note (same as the classical multi-class model)
    train_df = train_df.dropna(subset=['medical_specialty']).drop_duplicates(subset='transcription')
    test_df = test_df.dropna(subset=['medical_specialty']).drop_duplicates(subset='transcription')
    train_df = train_df[['transcription', 'medical_specialty']].copy()
    test_df = test_df[['transcription', 'medical_specialty']].copy()
    train_df['transcription'] = train_df['transcription'].astype(str)
    test_df['transcription'] = test_df['transcription'].astype(str)

    print(f'train: {train_df.shape}  |  test: {test_df.shape}')
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def encode_labels(train_df, test_df):
    '''specialty names -> numbers 0..20 (and the list of names to go back).'''
    classes = sorted(train_df['medical_specialty'].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_train = train_df['medical_specialty'].map(class_to_idx).astype(int).values
    y_test = test_df['medical_specialty'].map(class_to_idx).astype(int).values
    print(f'classes: {len(classes)}')
    return y_train, y_test, classes


# ------------------------Predictions-----------------------------------
def predict_probs(model, seqs, device, batch_size=64):
    '''probability of every class for every note (each row sums to 1).'''
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(seqs), batch_size):
            idx = list(range(start, min(start + batch_size, len(seqs))))
            X, lengths = make_batch(seqs, idx)
            probs.append(torch.softmax(model(X.to(device), lengths), dim=1).cpu().numpy())
    return np.vstack(probs)


def extra_metrics(y_true, probs):
    '''y_true: class numbers. probs: (notes, classes). prediction = most likely class.'''
    y_pred = probs.argmax(axis=1)
    top3 = np.argsort(probs, axis=1)[:, -3:]                         #the 3 best guesses per note
    return {
        'accuracy':        accuracy_score(y_true, y_pred),
        'macro F1':        f1_score(y_true, y_pred, average='macro', zero_division=0),
        'weighted F1':     f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'macro precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'macro recall':    recall_score(y_true, y_pred, average='macro', zero_division=0),
        'kappa':           cohen_kappa_score(y_true, y_pred),
        'top-3 accuracy':  float(np.mean([y in row for y, row in zip(y_true, top3)])),
    }


# ------------------------Training--------------------------------------
def train_model(kind, train_seqs, y_train, val_seqs, y_val, vocab_size, n_classes, device):
    cls = LSTMClassifier if kind == 'LSTM' else GRUClassifier
    model = cls(vocab_size, n_classes, dropout=MC_DROPOUT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
                 if USE_SCHEDULER else None)

    #rare specialties count more in the loss so macro F1 does not ignore them
    counts = np.bincount(y_train, minlength=n_classes)
    weights = torch.tensor((len(y_train) / (n_classes * np.maximum(counts, 1))) ** CLASS_WEIGHT_POWER,
                           dtype=torch.float32)
    #weights = torch.tensor(len(y_train) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=LABEL_SMOOTHING)

    best_f1, best_state, wait = -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = np.random.permutation(len(train_seqs))
        total = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            X, lengths = make_batch(train_seqs, idx)
            if TOKEN_DROPOUT > 0:
                drop = (torch.rand(X.shape) < TOKEN_DROPOUT) & (X != 0)
                X = X.masked_fill(drop, 1)                                        #1 = the unknown-word id
            y = torch.tensor(y_train[idx], dtype=torch.long).to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(X.to(device), lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(idx)

        val_pred = predict_probs(model, val_seqs, device).argmax(axis=1)
        val_f1 = f1_score(y_val, val_pred, average='macro', zero_division=0)
        print(f'epoch {epoch:2d} | train loss {total / len(order):.4f} | validation macro F1 {val_f1:.4f}')
        if scheduler is not None:
            scheduler.step(val_f1)

        if val_f1 > best_f1:                                         #to remember the best epoch
            best_f1, wait = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE_MC:
                print(f'no improvement for {PATIENCE_MC} epochs, stopping')
                break

    model.load_state_dict(best_state)
    return model

#def tfidf_probs(train_texts, y_train, test_texts):
#    '''class probabilities from a TF-IDF + logistic regression model (no neural network).'''
    #vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
    #clf = LogisticRegression(C=10, max_iter=2000, class_weight='balanced')
    #clf.fit(vec.fit_transform(train_texts), y_train)
    #return clf.predict_proba(vec.transform(test_texts))

# ----------------------------------------------------------------------
def main():
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}')

    train_df, test_df = read_data()
    y_train, y_test, classes = encode_labels(train_df, test_df)

    #10% of the train notes are held out as validation........stratifying keeps every class in both parts
    #tr_idx, val_idx = train_test_split(np.arange(len(train_df)), test_size=0.1,
     #                                  random_state=SEED, stratify=y_train)

    #vocab = build_vocab(train_df['transcription'].iloc[tr_idx])      #words from the training part only
    #print(f'vocabulary: {len(vocab)} words')
    #train_seqs = encode(train_df['transcription'], vocab, max_len=MC_MAX_LEN)
    #test_seqs = encode(test_df['transcription'], vocab, max_len=MC_MAX_LEN)
    names_true = [classes[i] for i in y_test]

    #tfidf_test = tfidf_probs(train_df['transcription'], y_train, test_df['transcription'])      #trying with tfidf hybrid model
    #print(f'TF-IDF alone: macro F1 {extra_metrics(y_test, tfidf_test)["macro F1"]:.4f}')

    summary = []
    for kind in MODELS:
        print(f'\n===== Bi{kind} =====')
        all_probs = []
        saved_states, saved_vocabs = [], []
        for s in SEEDS:
            set_seed(s)
            print(f'--- seed {s} ---')
            tr_s, val_s = train_test_split(np.arange(len(train_df)), test_size=0.1,
                                           random_state=s, stratify=y_train)   # a different 10% each seed
            vocab = build_vocab(train_df['transcription'].iloc[tr_s],
                                min_freq=MC_MIN_FREQ)  # vocab from this seed's training part only
            print(f'vocabulary: {len(vocab)} words')
            train_seqs = encode(train_df['transcription'], vocab, max_len=MC_MAX_LEN)
            test_seqs = encode(test_df['transcription'], vocab, max_len=MC_MAX_LEN)
            model = train_model(kind, [train_seqs[i] for i in tr_s], y_train[tr_s],
                                [train_seqs[i] for i in val_s], y_train[val_s],
                                len(vocab) + 2, len(classes), device)
            all_probs.append(predict_probs(model, test_seqs, device))
            saved_states.append({k: v.cpu() for k, v in model.state_dict().items()})
            saved_vocabs.append(vocab)
        test_probs = np.mean(all_probs, axis=0)                  #average the models' class probabilities
        if SAVE_MODELS:
            os.makedirs(MODEL_DIR, exist_ok=True)
            torch.save({'kind': kind, 'classes': classes, 'max_len': MC_MAX_LEN, 'dropout': MC_DROPOUT,
                        'state_dicts': saved_states, 'vocabs': saved_vocabs},
                       os.path.join(MODEL_DIR, f'rnn_multiclass_{kind}.pt'))
            print(f'saved models to {MODEL_DIR}')
        #print(f'RNN alone:    macro F1 {extra_metrics(y_test, test_probs)["macro F1"]:.4f}')
        #test_probs = HYBRID_WEIGHT * test_probs + (1 - HYBRID_WEIGHT) * tfidf_test
        names_pred = [classes[i] for i in test_probs.argmax(axis=1)]
        print(classification_report(names_true, names_pred, zero_division=0))

        scores = extra_metrics(y_test, test_probs)
        for name, value in scores.items():
            print(f'{name:16s} {value:.4f}')
        summary.append((kind, scores))

        if SAVE_RESULTS:
            evaluate_classification(names_true, names_pred, model_name=f'Bi{kind} (multi-class)', task='specialty')

    print('\nTEST metrics' + ('' if SAVE_RESULTS else '   (not saved)'))
    names = list(summary[0][1].keys())
    print(f'{"metric":16s} ' + ' '.join(f'{"Bi" + k:>8s}' for k, _ in summary))
    for n in names:
        print(f'{n:16s} ' + ' '.join(f'{s[n]:8.4f}' for _, s in summary))


if __name__ == '__main__':
    main()