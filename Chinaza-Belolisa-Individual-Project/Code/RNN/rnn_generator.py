# ------------------------Libraries------------------------------------
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.model_selection import train_test_split

#the shared evaluation file lives one folder up (Code/Evaluate.py)
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(CODE_DIR)
import Evaluate
from Evaluate import evaluate_generation

#reusing what is the same as the RNN classifiers (same folder)
from rnn_classifier import DATA_DIR, MODEL_DIR, PAD, UNK, set_seed, make_batch

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
# ----------------------------------------------------------------------
# Task: TEXT GENERATION. Read a medical transcription and write its one-sentence summary
# (instruction 'Summarize this medical transcription'; the target is task_output).
# Two systems, both scored with evaluate_generation (BLEU, ROUGE, METEOR) in the shared Evaluate.py:
#   1. Lead baseline : the first words of the note, as long as an average summary. No training.
#   2. RNN Seq2Seq   : GRU encoder reads the start of the note, GRU decoder writes the summary word by word,
#                      looking back at the note with dot-product attention at every step.
#                      With COPY = True, every step can also copy a word straight from the note.
#                      Run once with COPY = False and once with COPY = True to compare.
# ----------------------------------------------------------------------

# ------------------------Settings--------------------------------------
SEED = 42
INSTRUCTION = 'summar'        #rows whose instruction contains this word (same filter as DataPrep's docstring)
TASK = 'summary'              #task name written to results.csv
SOS, EOS = 2, 3               #extra reserved ids: start and end of a summary (0 = PAD, 1 = UNK)
MAX_SRC_LEN = 400             #words kept from the start of each note
MAX_TGT_LEN = 40              #words kept per summary
MIN_FREQ = 2                  #low, so rare note words (e.g. 'moyamoya') are in the vocabulary and can be copied
MAX_VOCAB = 30000
EMB_DIM = 128
HIDDEN = 256
DROPOUT = 0.5
LR = 1e-3
BATCH_SIZE = 32
EPOCHS = 30
PATIENCE = 5                  #stop if validation loss has not improved for this many epochs
SAVE_RESULTS = False          #True only for the final run, so rows are added to the SHARED results.csv
COPY = True                   #True: the decoder may also COPY words from the note (pointer-generator)
SAVE_MODELS = False           #True = also save the trained model for the Streamlit app (Code/Models/)

if not SAVE_RESULTS:          #experiments go to a scratch file next to this script, not the shared one
    Evaluate.RESULTS_FILE = os.path.join(OUT_DIR, 'scratch_results.csv')


# ------------------------Block 1: data---------------------------------
def read_data():
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))

    def task_rows(df):
        '''one row per note: the note and the target text of the chosen instruction'''
        df = df[df['instruction'].str.contains(INSTRUCTION, case=False)]
        df = df.dropna(subset=['transcription', 'task_output']).drop_duplicates(subset='transcription')
        return df[['transcription', 'task_output']].reset_index(drop=True)

    train_df, test_df = task_rows(train_df), task_rows(test_df)
    print(f'train: {train_df.shape}  |  test: {test_df.shape}')
    return train_df, test_df


# ------------------------Block 2: text -> numbers----------------------
def tokenize(text):
    '''lowercase words AND numbers (ages and doses matter in a summary); punctuation is dropped.
    The classifier's tokenizer drops numbers, which is why generation has its own.'''
    return re.findall(r'[a-z]+|\d+', str(text).lower())


def build_vocab(texts):
    '''one shared vocabulary for notes and summaries (the encoder and decoder share embeddings).'''
    counts = Counter(tok for t in texts for tok in tokenize(t))
    words = [w for w, c in counts.most_common(MAX_VOCAB) if c >= MIN_FREQ]
    itos = ['<pad>', '<unk>', '<sos>', '<eos>'] + words           #id -> word
    return {w: i for i, w in enumerate(itos)}, itos               #word -> id, id -> word


def encode_notes(texts, vocab):
    '''each note -> word ids of its FIRST MAX_SRC_LEN words (summaries describe the start of the note:
    the visit type, chief complaint or procedure, which is also why the lead baseline does well).'''
    return [[vocab.get(w, UNK) for w in tokenize(t)[:MAX_SRC_LEN]] or [UNK] for t in texts]


def encode_summaries(texts, vocab):
    '''each summary -> [<sos>, word ids..., <eos>]'''
    return [[SOS] + [vocab.get(w, UNK) for w in tokenize(t)][:MAX_TGT_LEN] + [EOS] for t in texts]


# ------------------------Block 3: baseline-----------------------------
def lead_baseline(texts, n_words):
    '''the simplest summary: the first n_words of the note. The RNN has to beat this.'''
    return [' '.join(tokenize(t)[:n_words]) for t in texts]


# ------------------------Block 4: model--------------------------------
class Seq2Seq(nn.Module):
    '''embedding -> GRU encoder over the note; GRU decoder + dot-product attention -> next word'''

    def __init__(self, vocab_size, emb_dim=EMB_DIM, hidden=HIDDEN, dropout=DROPOUT, copy=COPY):
        super().__init__()
        self.copy = copy
        self.gate = nn.Linear(2 * hidden + emb_dim, 1)                  #copy only: generate-vs-copy switch
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)   #shared by encoder and decoder
        self.encoder = nn.GRU(emb_dim, hidden, batch_first=True)
        self.decoder = nn.GRU(emb_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, vocab_size)                    #[decoder state ; context] -> word scores

    def encode(self, X, lengths):
        packed = pack_padded_sequence(self.drop(self.emb(X)), lengths, batch_first=True, enforce_sorted=False)
        H, h = self.encoder(packed)
        H, _ = pad_packed_sequence(H, batch_first=True, total_length=X.size(1))   #(batch, note words, hidden)
        return H, h                                     #all states, final state

    def step(self, word, h, H, X):
        '''one decoder step: read one word, attend over the note, score every next word.'''
        e = self.drop(self.emb(word))                                      #(batch, emb_dim)
        o, h = self.decoder(e.unsqueeze(1), h)                             #o: (batch, 1, hidden)
        o = o.squeeze(1)
        scores = (o.unsqueeze(1) @ H.transpose(1, 2)).squeeze(1)           #(batch, note words)
        scores = scores.masked_fill(X == PAD, float('-inf'))               #never look at padding
        attn = torch.softmax(scores, dim=1)                                #attention weights, sum to 1
        context = (attn.unsqueeze(1) @ H).squeeze(1)                       #weighted sum of note states
        word_scores = self.out(self.drop(torch.cat([o, context], dim=1)))  #(batch, vocab)
        if not self.copy:
            return word_scores, h

        #pointer-generator: p_gen = chance of GENERATING from the vocabulary, 1 - p_gen = chance of COPYING.
        #Copy probability of a note word = its attention weight, added onto that word's id.
        p_gen = torch.sigmoid(self.gate(torch.cat([o, context, e], dim=1)))   #(batch, 1)
        probs = p_gen * torch.softmax(word_scores, dim=1)
        probs = probs.scatter_add(1, X, (1 - p_gen) * attn)                #add copy chances onto note word ids
        #return log-probabilities: CrossEntropyLoss and argmax use them unchanged
        #(log_softmax of log-probabilities that already sum to 1 changes nothing)
        return torch.log(probs + 1e-12), h

    def forward(self, X, lengths, Y):
        '''teacher forcing: the decoder reads the TRUE previous word and predicts the next one.'''
        H, h = self.encode(X, lengths)
        logits = []
        for t in range(Y.size(1) - 1):                  #read Y[:, t], predict Y[:, t+1]
            out, h = self.step(Y[:, t], h, H, X)
            logits.append(out)
        return torch.stack(logits, dim=1)               #(batch, summary words - 1, vocab)

    @torch.no_grad()
    def generate(self, X, lengths, max_len=MAX_TGT_LEN):
        '''greedy decoding: start from <sos>, always take the most likely ALLOWED next word.
        Two rules: never write <unk>, and never write the same pair of words twice
        (like no_repeat_ngram_size=2 in the class GPT-2 code), which stops loops such as "lobe lobe lobe".'''
        H, h = self.encode(X, lengths)
        word = torch.full((X.size(0),), SOS, device=X.device)
        used_pairs = [{} for _ in range(X.size(0))]       #per note: previous word -> words already written after it
        out = []
        for _ in range(max_len):
            prev = word.tolist()
            scores, h = self.step(word, h, H, X)
            scores[:, UNK] = float('-inf')
            for b, p in enumerate(prev):
                banned = list(used_pairs[b].get(p, []))
                if banned:
                    scores[b, banned] = float('-inf')
            word = scores.argmax(dim=1)
            for b, (p, w) in enumerate(zip(prev, word.tolist())):
                used_pairs[b].setdefault(p, set()).add(w)
            out.append(word)
        out = torch.stack(out, dim=1).tolist()
        return [seq[:seq.index(EOS)] if EOS in seq else seq for seq in out]   #cut at <eos>


def rouge_l(references, predictions):
    '''average ROUGE-L F1. Used ONLY on the validation notes, to choose settings (never on test).'''
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    return float(np.mean([scorer.score(r, p)['rougeL'].fmeasure for r, p in zip(references, predictions)]))


# ------------------------Block 5: training-----------------------------
def run_epoch(model, notes, summaries, loss_fn, device, optimizer=None):
    '''one pass over the data; trains if an optimizer is given, otherwise only measures the loss.'''
    training = optimizer is not None
    model.train(training)
    order = np.random.permutation(len(notes)) if training else np.arange(len(notes))
    total = 0.0
    for start in range(0, len(order), BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        X, lengths = make_batch(notes, idx)               #padded notes (reused from rnn_classifier)
        Y, _ = make_batch(summaries, idx)                 #padded summaries, same function
        Y = Y.to(device)
        with torch.set_grad_enabled(training):
            logits = model(X.to(device), lengths, Y)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), Y[:, 1:].reshape(-1))
        if training:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total += loss.item() * len(idx)
    return total / len(notes)


def train_model(train_notes, train_sums, val_notes, val_sums, vocab_size, device):
    model = Seq2Seq(vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)       #padding positions are not targets

    best_loss, best_state, wait = float('inf'), None, 0
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_notes, train_sums, loss_fn, device, optimizer)
        val_loss = run_epoch(model, val_notes, val_sums, loss_fn, device)
        print(f'epoch {epoch:2d} | train loss {train_loss:.4f} | validation loss {val_loss:.4f}')

        if val_loss < best_loss:                          #remember the best epoch
            best_loss, wait = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f'no improvement for {PATIENCE} epochs, stopping')
                break

    model.load_state_dict(best_state)
    return model


def generate_summaries(model, notes, itos, device, batch_size=64):
    model.eval()
    texts = []
    for start in range(0, len(notes), batch_size):
        idx = list(range(start, min(start + batch_size, len(notes))))
        X, lengths = make_batch(notes, idx)
        for seq in model.generate(X.to(device), lengths):
            texts.append(' '.join(itos[i] for i in seq))
    return texts


# ------------------------Block 6: run everything-----------------------
def main():
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}')

    train_df, test_df = read_data()
    #references in the same form the model writes (lowercase, no punctuation), so BLEU/ROUGE/METEOR
    #compare words, not capital letters or full stops
    references = [' '.join(tokenize(t)) for t in test_df['task_output']]

    # 1. Lead baseline
    avg_len = int(round(np.mean([len(tokenize(t)) for t in train_df['task_output']])))
    print(f'average summary length (train): {avg_len} words')
    evaluate_generation(references, lead_baseline(test_df['transcription'], avg_len),
                        model_name=f'Lead-{avg_len} baseline', task=TASK)

    # 2. RNN Seq2Seq with attention
    #10% of the train notes are held out as validation (early stopping & choosing settings)
    tr_idx, val_idx = train_test_split(np.arange(len(train_df)), test_size=0.1, random_state=SEED)
    vocab, itos = build_vocab(list(train_df['transcription'].iloc[tr_idx]) +
                              list(train_df['task_output'].iloc[tr_idx]))   #training part only
    print(f'vocabulary: {len(itos)} words')
    notes = encode_notes(train_df['transcription'], vocab)
    sums = encode_summaries(train_df['task_output'], vocab)
    test_notes = encode_notes(test_df['transcription'], vocab)

    model = train_model([notes[i] for i in tr_idx], [sums[i] for i in tr_idx],
                        [notes[i] for i in val_idx], [sums[i] for i in val_idx], len(itos), device)
    #validation score: compare settings (COPY, MAX_SRC_LEN, ...) with THIS number, not the test scores
    val_refs = [' '.join(tokenize(train_df['task_output'].iloc[i])) for i in val_idx]
    val_preds = generate_summaries(model, [notes[i] for i in val_idx], itos, device)
    print(f'validation ROUGE-L: {rouge_l(val_refs, val_preds):.4f}')

    predictions = generate_summaries(model, test_notes, itos, device)

    for i in range(3):                                    #a few examples to read
        print(f'\nREFERENCE: {references[i]}\nGENERATED: {predictions[i]}')
    name = 'GRU Seq2Seq + attention + copy' if COPY else 'GRU Seq2Seq + attention'
    evaluate_generation(references, predictions, model_name=name, task=TASK)

    if SAVE_MODELS:                                       #for the Streamlit app
        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save({'state_dict': model.state_dict(), 'itos': itos, 'copy': COPY},
                   os.path.join(MODEL_DIR, 'rnn_generator.pt'))
        print(f'saved model to {MODEL_DIR}')


if __name__ == '__main__':
    main()
