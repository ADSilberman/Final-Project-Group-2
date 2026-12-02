# ------------------------Libraries------------------------------------
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from joblib import dump

# shared evaluation file lives one folder up (Code/Evaluate.py)
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(CODE_DIR)
from Evaluate import evaluate_multilabel

# reuse the keyword lists and the rule engine from the multi-class script (same folder)
from ClassicalModel import MANUAL_KEYWORDS, N_AUTO_KEYWORDS, RuleFeatures

DATA_DIR = os.path.join(CODE_DIR, 'Data')
OUT_DIR = os.path.dirname(os.path.abspath(__file__))     # saves models next to this script
# ----------------------------------------------------------------------
# Task: MULTI-LABEL specialty classification. A note can have several labels at once
# (e.g. Orthopedic AND Surgery), taken from the all_labels column made by DataPrep.py.
# Each label gets its own yes/no decision (one-vs-rest), instead of picking one winner.
# Three models, all evaluated with evaluate_multilabel in the shared Evaluate.py:
#   1. Rule-based : same keyword scores as the multi-class model, but predict EVERY label whose
#                   score is above a threshold (threshold chosen on the TRAIN notes).
#   2. Classical  : TF-IDF word + char features, one LinearSVC per label (OneVsRestClassifier).
#   3. Hybrid     : same as Classical, plus the rule scores as extra features.
# Every note gets at least one label: if no label passes, the top-scoring label is used.
# ----------------------------------------------------------------------

MIN_LABEL_NOTES = 50        # labels with fewer notes (train + test) are not predicted
THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]   # tried for the rule-based model


# ------------------------Data------------------------------------------
def read_data():
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))

    # one row per note; all_labels holds every label, e.g. 'Orthopedic|Surgery'
    train_df = train_df.dropna(subset=['all_labels']).drop_duplicates(subset='transcription')
    test_df = test_df.dropna(subset=['all_labels']).drop_duplicates(subset='transcription')
    train_df = train_df[['transcription', 'all_labels']].copy()
    test_df = test_df[['transcription', 'all_labels']].copy()
    train_df['transcription'] = train_df['transcription'].astype(str)
    test_df['transcription'] = test_df['transcription'].astype(str)

    # turn 'Orthopedic|Surgery' into ['Orthopedic', 'Surgery']
    train_df['labels'] = train_df['all_labels'].str.split('|')
    test_df['labels'] = test_df['all_labels'].str.split('|')

    # keep only labels with enough notes (too few examples to learn from or test fairly)
    counts = pd.concat([train_df['labels'], test_df['labels']]).explode().value_counts()
    keep = set(counts[counts >= MIN_LABEL_NOTES].index)
    train_df['labels'] = train_df['labels'].apply(lambda ls: [l for l in ls if l in keep])
    test_df['labels'] = test_df['labels'].apply(lambda ls: [l for l in ls if l in keep])

    # notes left with no label can't be used here
    train_df = train_df[train_df['labels'].str.len() > 0].reset_index(drop=True)
    test_df = test_df[test_df['labels'].str.len() > 0].reset_index(drop=True)

    print(f'shape of train Data is {train_df.shape}  |  shape of test Data is {test_df.shape}')
    print(f'labels kept: {len(keep)}  |  avg labels per note (train): {train_df["labels"].str.len().mean():.2f}')
    return train_df, test_df


def binarize(train_df, test_df):
    '''Lists of labels -> 0/1 tables (one column per label).'''
    mlb = MultiLabelBinarizer()
    Y_train = mlb.fit_transform(train_df['labels'])
    Y_test = mlb.transform(test_df['labels'])
    return Y_train, Y_test, mlb


def at_least_one(Y_pred, scores):
    '''If a note got no label, give it its highest-scoring label.'''
    Y_pred = Y_pred.copy()
    empty = Y_pred.sum(axis=1) == 0
    Y_pred[empty, scores[empty].argmax(axis=1)] = 1
    return Y_pred


# ------------------------Rule-based part-------------------------------
def learn_keywords_multilabel(texts, Y, label_names, n=N_AUTO_KEYWORDS):
    '''Same scoring as the multi-class version, but a note counts for EVERY label it has.
    Score = (share of notes WITH the label that contain the word) - (share of notes WITHOUT it).'''
    cv = CountVectorizer(stop_words='english', binary=True, min_df=5, token_pattern=r'(?u)\b[a-zA-Z]{3,}\b')
    X = cv.fit_transform(texts)
    vocab = np.array(cv.get_feature_names_out())

    keywords = {}
    for j, c in enumerate(label_names):
        in_c = Y[:, j] == 1                                  # notes that have this label
        p_in = np.asarray(X[in_c].mean(axis=0)).ravel()
        p_out = np.asarray(X[~in_c].mean(axis=0)).ravel()
        score = p_in - p_out
        top = [i for i in np.argsort(score)[::-1][:n] if score[i] > 0]
        keywords[str(c)] = [str(vocab[i]) for i in top]

    for c, words in MANUAL_KEYWORDS.items():                 # add the manual keywords first
        if c in keywords:
            keywords[c] = list(dict.fromkeys(words + keywords[c]))
    return keywords


class MultiLabelRuleFeatures(RuleFeatures):
    '''Same rule engine as RuleFeatures (matcher + scores), but fit() takes a 0/1 label table.
    The score columns follow label_names, so column j = label j.'''

    def __init__(self, label_names=None):
        self.label_names = label_names

    def fit(self, X, y=None):
        self.keywords_ = learn_keywords_multilabel(list(X), np.asarray(y), self.label_names)
        self.classes_ = [str(c) for c in self.label_names]
        return self


def rule_based_predict(rules, texts, threshold):
    scores = rules.transform(texts).toarray()
    Y_pred = (scores >= threshold).astype(int)                # every label above the threshold
    Y_pred[scores.sum(axis=1) == 0] = 0                       # nothing matched at all
    return at_least_one(Y_pred, scores)


def choose_threshold(rules, texts, Y_true):
    '''Pick the threshold with the best macro F1 on the TRAIN notes (never on test).'''
    best = max(THRESHOLDS, key=lambda t: f1_score(Y_true, rule_based_predict(rules, texts, t),
                                                  average='macro', zero_division=0))
    print(f'chosen threshold (on train): {best}')
    return best


# ------------------------Classical / Hybrid part-----------------------
def make_vectorizer(label_names, use_rules=False):
    parts = [
        ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents='unicode')),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                 max_features=300000)),
    ]
    if use_rules:
        parts.append(('rules', MultiLabelRuleFeatures(label_names)))
    return FeatureUnion(parts)


def model_training(train_df, Y_train, label_names, use_rules=False):
    vectorizer = make_vectorizer(label_names, use_rules)
    X_train = vectorizer.fit_transform(train_df['transcription'], Y_train)
    model = OneVsRestClassifier(LinearSVC(C=0.3, random_state=42))   # one yes/no SVM per label
    model.fit(X_train, Y_train)
    return model, vectorizer


def model_testing(model, vectorizer, test_df):
    X_test = vectorizer.transform(test_df['transcription'])
    scores = model.decision_function(X_test)                 # > 0 means "yes" for that label
    Y_pred = (scores > 0).astype(int)
    return at_least_one(Y_pred, scores)


# ------------------------Saving----------------------------------------
def save(obj, name):
    dump(obj, os.path.join(OUT_DIR, name))


def save_keywords(keywords):
    with open(os.path.join(OUT_DIR, 'keywords_multilabel.json'), 'w') as f:
        json.dump(keywords, f, indent=2)


# ----------------------------------------------------------------------
def main():
    train_df, test_df = read_data()
    Y_train, Y_test, mlb = binarize(train_df, test_df)
    label_names = mlb.classes_
    save(mlb, 'multilabel_binarizer.joblib')

    # 1. Rule-based
    rules = MultiLabelRuleFeatures(label_names).fit(train_df['transcription'], Y_train)
    threshold = choose_threshold(rules, train_df['transcription'], Y_train)
    Y_pred = rule_based_predict(rules, test_df['transcription'], threshold)
    evaluate_multilabel(Y_test, Y_pred, label_names, model_name='Rule-Based (multi-label)')
    save_keywords(rules.keywords_)

    # 2. Classical (TF-IDF + one LinearSVC per label)
    model, vectorizer = model_training(train_df, Y_train, label_names, use_rules=False)
    Y_pred = model_testing(model, vectorizer, test_df)
    evaluate_multilabel(Y_test, Y_pred, label_names, model_name='TF-IDF + LinearSVC (multi-label)')
    save(model, 'multilabel_classical_model.joblib')
    save(vectorizer, 'multilabel_classical_vectorizer.joblib')

    # 3. Hybrid (TF-IDF + rule features + one LinearSVC per label)
    model, vectorizer = model_training(train_df, Y_train, label_names, use_rules=True)
    Y_pred = model_testing(model, vectorizer, test_df)
    evaluate_multilabel(Y_test, Y_pred, label_names, model_name='Hybrid (Rules + TF-IDF + LinearSVC) (multi-label)')
    save(model, 'multilabel_hybrid_model.joblib')
    save(vectorizer, 'multilabel_hybrid_vectorizer.joblib')


if __name__ == '__main__':
    main()