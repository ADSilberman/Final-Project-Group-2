# ------------------------Libraries------------------------------------
import os
import re
import sys
import random
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (f1_score, classification_report, roc_auc_score, average_precision_score,
                             jaccard_score, hamming_loss, accuracy_score, precision_score, recall_score)

#the shared evaluation file lives one folder up
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(CODE_DIR)
from Evaluate import evaluate_multilabel

DATA_DIR = os.path.join(CODE_DIR, 'Data')
MODEL_DIR = os.path.join(CODE_DIR, 'Models')

# ------------------------Settings--------------------------------------
SEED = 42
PAD, UNK = 0, 1               #reserved word ids: padding and unknown word
MAX_LEN = 400                 #words kept per note (first half + last half)
MIN_FREQ = 3                  #a word must appear this often in train to get its own id
MAX_VOCAB = 30000
EMB_DIM = 128
HIDDEN = 128
DROPOUT = 0.5
LR = 3e-3
BATCH_SIZE = 32
EPOCHS = 40
PATIENCE = 8                  #stop if validation F1 has not improved for this many epochs
THRESHOLDS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9]
SAVE_RESULTS = False           #if final then make True so that addedto the SHARED results.csv. Keeping False while running my experiments.
MODELS = ['GRU', 'LSTM']      #each one gets a full training run and is compared at the end
WEIGHT_DECAY = 1e-4
SEEDS = [42, 43, 44, 45, 46]
SAVE_MODELS = False            #True = also save the trained models for the Streamlit app (Code/Models/)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------Block 1: data---------------------------------
def read_data():
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))

    #same as Dania's notes - single-label notes only, one row per note
    train_df = train_df.dropna(subset=['medical_specialty', 'all_labels']).drop_duplicates(subset='transcription')
    test_df = test_df.dropna(subset=['medical_specialty', 'all_labels']).drop_duplicates(subset='transcription')
    train_df = train_df[['transcription', 'all_labels', 'medical_specialty']].copy()
    test_df = test_df[['transcription', 'all_labels', 'medical_specialty']].copy()

    #'Orthopedic|Surgery' -> ['Orthopedic', 'Surgery']
    train_df['labels'] = train_df['all_labels'].str.split('|')
    test_df['labels'] = test_df['all_labels'].str.split('|')

    #keep only labels that are also single-label classes
    keep = set(train_df['medical_specialty'])
    train_df['labels'] = train_df['labels'].apply(lambda ls: [l for l in ls if l in keep])
    test_df['labels'] = test_df['labels'].apply(lambda ls: [l for l in ls if l in keep])

    print(f'train: {train_df.shape}  |  test: {test_df.shape}  |  labels kept: {len(keep)}')
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def binarize(train_df, test_df):
    mlb = MultiLabelBinarizer()
    Y_train = mlb.fit_transform(train_df['labels'])    #fit on train only
    Y_test = mlb.transform(test_df['labels'])
    return Y_train, Y_test, mlb


# ------------------------Block 2: text -> numbers----------------------
def tokenize(text):
    return re.findall(r'[a-z]+', text.lower())          #lowercase words only


def build_vocab(texts, min_freq=MIN_FREQ, max_size=MAX_VOCAB):
    '''word -> id, for words seen at least min_freq times in the training notes.'''
    counts = Counter(tok for t in texts for tok in tokenize(t))
    words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
    return {w: i + 2 for i, w in enumerate(words)}      #ids 0 and 1 are reserved


def encode(texts, vocab, max_len=MAX_LEN):
    '''each note -> list of word ids. Long notes keep the first and the last half of max_len words.'''
    seqs = []
    for t in texts:
        toks = tokenize(t)
        if len(toks) > max_len:
            half = max_len // 2
            toks = toks[:half] + toks[-half:]
        seqs.append([vocab.get(tok, UNK) for tok in toks] or [UNK])
    return seqs


# ------------------------Block 3: batches------------------------------
def make_batch(seqs, idx):
    '''pick the notes in idx and pad them to the same length with 0s.'''
    batch = [seqs[i] for i in idx]
    lengths = torch.tensor([len(s) for s in batch])
    X = torch.zeros(len(batch), int(lengths.max()), dtype=torch.long)
    for r, s in enumerate(batch):
        X[r, :len(s)] = torch.tensor(s)
    return X, lengths


# ------------------------Block 4: models-------------------------------
class GRUClassifier(nn.Module):
    '''embedding -> bidirectional GRU -> max + mean pooling -> one score per label'''

    def __init__(self, vocab_size, n_labels, emb_dim=EMB_DIM, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, n_labels)

    def forward(self, X, lengths):
        e = self.drop(self.emb(X))                                   #(batch, words, emb_dim)
        packed = pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        H, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=X.size(1))
        mask = (X != PAD).unsqueeze(-1)                              #True on real words
        h_max = H.masked_fill(~mask, -1e9).max(dim=1).values         #strongest signal per feature
        h_mean = (H * mask).sum(dim=1) / mask.sum(dim=1)             #average over real words
        return self.out(self.drop(torch.cat([h_max, h_mean], dim=1)))


class LSTMClassifier(nn.Module):
    '''embedding -> bidirectional LSTM -> max + mean pooling -> one score per label'''

    def __init__(self, vocab_size, n_labels, emb_dim=EMB_DIM, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, n_labels)

    def forward(self, X, lengths):
        e = self.drop(self.emb(X))
        packed = pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        H, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=X.size(1))
        mask = (X != PAD).unsqueeze(-1)
        h_max = H.masked_fill(~mask, -1e9).max(dim=1).values
        h_mean = (H * mask).sum(dim=1) / mask.sum(dim=1)
        return self.out(self.drop(torch.cat([h_max, h_mean], dim=1)))


# ------------------------Block 5: predictions and thresholds-----------
def predict_probs(model, seqs, device, batch_size=64):
    '''probability (0-1) of every label for every note.'''
    model.eval()
    probs = []
    with torch.no_grad():                                            #predicting
        for start in range(0, len(seqs), batch_size):
            idx = list(range(start, min(start + batch_size, len(seqs))))
            X, lengths = make_batch(seqs, idx)
            probs.append(torch.sigmoid(model(X.to(device), lengths)).cpu().numpy())
    return np.vstack(probs)


def at_least_one(Y_pred, scores):
    '''If a note got no label, give it its highest-scoring label (same rule as Dania).'''
    Y_pred = Y_pred.copy()
    empty = Y_pred.sum(axis=1) == 0
    Y_pred[empty, scores[empty].argmax(axis=1)] = 1
    return Y_pred


def apply_threshold(probs, threshold):
    return at_least_one((probs >= threshold).astype(int), probs)


def choose_threshold(probs, Y_true):
    '''Pick the threshold with the best macro F1 on the VALIDATION notes (never on test).'''
    best = max(THRESHOLDS, key=lambda t: f1_score(Y_true, apply_threshold(probs, t), average='macro', zero_division=0))
    print(f'chosen threshold (on validation): {best}')
    return best

def extra_metrics(Y_true, Y_pred, probs):
    '''metrics beyond macro F1. Y_pred is 0/1, probs are the model's 0-1 scores.'''
    return {
        'macro F1':        f1_score(Y_true, Y_pred, average='macro', zero_division=0),
        'micro F1':        f1_score(Y_true, Y_pred, average='micro', zero_division=0),
        'samples F1':      f1_score(Y_true, Y_pred, average='samples', zero_division=0),
        'macro precision': precision_score(Y_true, Y_pred, average='macro', zero_division=0),
        'macro recall':    recall_score(Y_true, Y_pred, average='macro', zero_division=0),
        'jaccard':         jaccard_score(Y_true, Y_pred, average='samples', zero_division=0),
        'subset accuracy': accuracy_score(Y_true, Y_pred),
        'hamming loss':    hamming_loss(Y_true, Y_pred),
        'ROC-AUC macro':   roc_auc_score(Y_true, probs, average='macro'),
        'PR-AUC macro':    average_precision_score(Y_true, probs, average='macro'),
    }

# ------------------------Block 6: training-----------------------------
def train_model(kind, train_seqs, Y_train, val_seqs, Y_val, vocab_size, device):
    cls = LSTMClassifier if kind == 'LSTM' else GRUClassifier
    model = cls(vocab_size, Y_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    #rare labels get a bigger weight on their "yes" examples (capped at 3), so they are not ignored
    pos = Y_train.sum(axis=0)
    pos_weight = torch.tensor(np.clip((len(Y_train) - pos) / np.maximum(pos, 1), 1, 3), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))

    best_f1, best_state, wait = -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = np.random.permutation(len(train_seqs))
        total = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            X, lengths = make_batch(train_seqs, idx)
            y = torch.tensor(Y_train[idx], dtype=torch.float32).to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(X.to(device), lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(idx)

        val_probs = predict_probs(model, val_seqs, device)
        val_f1 = max(f1_score(Y_val, apply_threshold(val_probs, t), average='macro', zero_division=0)
                     for t in THRESHOLDS)
        print(f'epoch {epoch:2d} | train loss {total / len(order):.4f} | validation macro F1 {val_f1:.4f}')

        if val_f1 > best_f1:
            best_f1, wait = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f'no improvement for {PATIENCE} epochs, stopping')
                break

    model.load_state_dict(best_state)
    return model


# ------------------------Block 7/8: run everything---------------------
def main():
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}')

    train_df, test_df = read_data()
    Y_train, Y_test, mlb = binarize(train_df, test_df)
    label_names = mlb.classes_

    #10% of the train notes are held out as validation (early stopping + threshold choice)
    tr_idx, val_idx = train_test_split(np.arange(len(train_df)), test_size=0.1, random_state=SEED)

    vocab = build_vocab(train_df['transcription'].iloc[tr_idx])      #words from the training part only
    print(f'vocabulary: {len(vocab)} words')
    train_seqs = encode(train_df['transcription'], vocab)
    test_seqs = encode(test_df['transcription'], vocab)

    summary = []
    for kind in MODELS:
        print(f'\n===== Bi{kind} =====')
        val_list, test_list = [], []
        saved_states = []
        for s in SEEDS:
            set_seed(s)
            print(f'--- seed {s} ---')
            model = train_model(kind, [train_seqs[i] for i in tr_idx], Y_train[tr_idx],
                                [train_seqs[i] for i in val_idx], Y_train[val_idx],
                                len(vocab) + 2, device)
            val_list.append(predict_probs(model, [train_seqs[i] for i in val_idx], device))
            test_list.append(predict_probs(model, test_seqs, device))
            saved_states.append({k: v.cpu() for k, v in model.state_dict().items()})
        val_probs = np.mean(val_list, axis=0)                        #average the models' probabilities
        test_probs = np.mean(test_list, axis=0)

        threshold = choose_threshold(val_probs, Y_train[val_idx])
        if SAVE_MODELS:
            os.makedirs(MODEL_DIR, exist_ok=True)
            torch.save({'kind': kind, 'label_names': [str(l) for l in label_names], 'max_len': MAX_LEN,
                        'dropout': DROPOUT, 'threshold': threshold, 'vocab': vocab,
                        'state_dicts': saved_states},
                       os.path.join(MODEL_DIR, f'rnn_multilabel_{kind}.pt'))
            print(f'saved models to {MODEL_DIR}')
        Y_pred = apply_threshold(test_probs, threshold)
        print(classification_report(Y_test, Y_pred, target_names=list(label_names), zero_division=0))

        scores = extra_metrics(Y_test, Y_pred, test_probs)
        for name, value in scores.items():
            print(f'{name:16s} {value:.4f}')
        summary.append((kind, scores))

        if SAVE_RESULTS:
            evaluate_multilabel(Y_test, Y_pred, label_names, model_name=f'Bi{kind} head+tail (multi-label)')

    print('\nTEST metrics' + ('' if SAVE_RESULTS else '   (not saved)'))
    names = list(summary[0][1].keys())
    print(f'{"metric":16s} ' + ' '.join(f'{"Bi" + k:>8s}' for k, _ in summary))
    for n in names:
        print(f'{n:16s} ' + ' '.join(f'{s[n]:8.4f}' for _, s in summary))


if __name__ == '__main__':
    main()