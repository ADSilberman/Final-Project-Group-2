# ------------------------Libraries------------------------------------
import os
import sys
import pandas as pd
import spacy
import streamlit as st
from sklearn import metrics
import numpy as np
import torch

# the models are defined in Code/Classical/ClassicalModel.py and MultiLabelModel.py, so we reuse them from there
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(CODE_DIR, 'Classical'))
sys.path.append(os.path.join(CODE_DIR, 'RNN'))
import ClassicalModel as cm
import MultiLabelModel as ml
from rnn_classifier import encode, make_batch, GRUClassifier, LSTMClassifier, apply_threshold
import rnn_generator as gen                              #summary generation (Code/RNN/rnn_generator.py)

# ----------------------------------------------------------------------
# Streamlit demo for the medical specialty classification task (Group 2).
# Run from the Code/ folder (after python DataPrep.py):
#     streamlit run App/app.py
#     python3 -m streamlit run App/app.py --server.port 8888     (on the AWS box)
#
# Two tasks, chosen in the sidebar:
#   Multi-class : one specialty per note (ClassicalModel.py)
#   Multi-label : every specialty that fits the note (MultiLabelModel.py)
# For each task the app trains three models on the train notes the first time the task is used
# (about 20-30 seconds; st.cache_resource makes this happen only once):
#   1. Rule-based : keyword lists per specialty
#   2. Classical  : TF-IDF + LinearSVC (one LinearSVC per label for multi-label)
#   3. Hybrid     : rule scores + TF-IDF + LinearSVC
# Then you paste a transcription (or pick a random test note) and see the predicted specialty
# (or specialties), the top scores, and which keywords were found in the note.
#   Summary     : a one-sentence summary of the note (RNN/rnn_generator.py, Transformer/t5_summarizer.py)
# ----------------------------------------------------------------------

TASKS = ['Multi-class (one specialty)', 'Multi-label (all fitting specialties)', 'Summary generation']
MODEL_NAMES = ['TF-IDF + LinearSVC', 'Hybrid (Rules + TF-IDF + LinearSVC)', 'Rule-Based']
TOP_K = 5        # how many specialties to show in the chart
RNN_NAMES = ['BiGRU', 'BiLSTM']                         # need Code/Models/*.pt (run rnn_classifier.py / rnn_multiclass.py with SAVE_MODELS = True)
MODEL_DIR = os.path.join(CODE_DIR, 'Models')
GEN_NAMES = ['GRU Seq2Seq + copy', 'T5 (fine-tuned t5-base)']   #need Code/Models/rnn_generator.pt and t5_summarizer/
                                                        #(run rnn_generator.py / t5_summarizer.py with SAVE_MODELS = True)


# ------------------------Training (runs once)--------------------------
@st.cache_resource(show_spinner='Training the multi-class models (first run only, about 20 seconds)...')
def train_models():
    train_df, test_df = cm.read_data()
    y_test = test_df['medical_specialty']

    rules = cm.RuleFeatures().fit(train_df['transcription'], train_df['medical_specialty'])
    majority = train_df['medical_specialty'].mode()[0]
    models = {'Rule-Based': rules, 'majority': majority}
    test_preds = {'Rule-Based': cm.rule_based_predict(rules, test_df['transcription'], fallback=majority)}

    for name, use_rules in [(MODEL_NAMES[0], False), (MODEL_NAMES[1], True)]:
        model, vectorizer = cm.model_training(train_df, use_rules=use_rules)
        models[name] = (model, vectorizer)
        test_preds[name] = cm.model_testing(model, vectorizer, test_df)

    # test set scores, computed the same way as Evaluate.py
    rows = []
    for name in MODEL_NAMES:
        rows.append({'model': name,
                     'accuracy': metrics.accuracy_score(y_test, test_preds[name]),
                     'f1_macro': metrics.f1_score(y_test, test_preds[name], average='macro', zero_division=0),
                     'cohen_kappa': metrics.cohen_kappa_score(y_test, test_preds[name])})
    return models, test_df, pd.DataFrame(rows)


@st.cache_resource(show_spinner='Training the multi-label models (first time only, about 30 seconds)...')
def train_multilabel_models():
    train_df, test_df = ml.read_data()
    Y_train, Y_test, mlb = ml.binarize(train_df, test_df)
    label_names = [str(c) for c in mlb.classes_]

    rules = ml.MultiLabelRuleFeatures(mlb.classes_).fit(train_df['transcription'], Y_train)
    threshold = ml.choose_threshold(rules, train_df['transcription'], Y_train)     # chosen on train, not test
    models = {'Rule-Based': rules, 'threshold': threshold, 'label_names': label_names,
              'majority': train_df['labels'].explode().mode()[0]}
    test_preds = {'Rule-Based': ml.rule_based_predict(rules, test_df['transcription'], threshold)}

    for name, use_rules in [(MODEL_NAMES[0], False), (MODEL_NAMES[1], True)]:
        model, vectorizer = ml.model_training(train_df, Y_train, mlb.classes_, use_rules=use_rules)
        models[name] = (model, vectorizer)
        test_preds[name] = ml.model_testing(model, vectorizer, test_df)

    # test set scores, computed the same way as evaluate_multilabel in Evaluate.py
    rows = []
    for name in MODEL_NAMES:
        Y_pred = test_preds[name]
        rows.append({'model': name,
                     'f1_micro': metrics.f1_score(Y_test, Y_pred, average='micro', zero_division=0),
                     'f1_macro': metrics.f1_score(Y_test, Y_pred, average='macro', zero_division=0),
                     'subset_accuracy': metrics.accuracy_score(Y_test, Y_pred),
                     'hamming_loss': metrics.hamming_loss(Y_test, Y_pred)})

    true_labels = dict(zip(test_df['transcription'], test_df['labels']))     # note -> its true labels
    return models, true_labels, pd.DataFrame(rows)

# ------------------------RNN -------------------------
def rnn_file(name, multilabel):
    task = 'multilabel' if multilabel else 'multiclass'
    return os.path.join(MODEL_DIR, f'rnn_{task}_{name[2:]}.pt')       # 'BiGRU' -> rnn_multiclass_GRU.pt


@st.cache_resource(show_spinner='Loading the RNN models...')
def load_rnn(name, multilabel):
    '''The 5 seeds of one RNN, ready to predict.'''
    bundle = torch.load(rnn_file(name, multilabel), map_location='cpu')
    cls = LSTMClassifier if bundle['kind'] == 'LSTM' else GRUClassifier
    if multilabel:
        classes = bundle['label_names']
        vocabs = [bundle['vocab']] * len(bundle['state_dicts'])      # one vocabulary shared by all seeds
    else:
        classes = bundle['classes']
        vocabs = bundle['vocabs']                                    # every seed has its own vocabulary
    members = []
    for state, vocab in zip(bundle['state_dicts'], vocabs):
        model = cls(len(vocab) + 2, len(classes), dropout=bundle['dropout'])
        model.load_state_dict(state)
        model.eval()
        members.append((model, vocab))
    return {'members': members, 'classes': classes, 'max_len': bundle['max_len'],
            'threshold': bundle.get('threshold')}


def rnn_scores(name, text, multilabel):
    '''Probability of every specialty: the average of the 5 seeds, highest first.'''
    rnn = load_rnn(name, multilabel)
    probs = []
    for model, vocab in rnn['members']:
        seqs = encode([text], vocab, max_len=rnn['max_len'])
        X, lengths = make_batch(seqs, [0])
        with torch.no_grad():
            out = model(X, lengths)
            probs.append((torch.sigmoid(out) if multilabel else torch.softmax(out, dim=1)).numpy()[0])
    return pd.Series(np.mean(probs, axis=0), index=rnn['classes']).sort_values(ascending=False)

def rnn_test_probs(name, multilabel, texts):
    '''Average of the 5 seeds' probabilities for many notes at once (one row per note).'''
    rnn = load_rnn(name, multilabel)
    all_probs = []
    for model, vocab in rnn['members']:
        seqs = encode(texts, vocab, max_len=rnn['max_len'])
        probs = []
        with torch.no_grad():
            for start in range(0, len(seqs), 64):
                X, lengths = make_batch(seqs, list(range(start, min(start + 64, len(seqs)))))
                out = model(X, lengths)
                probs.append((torch.sigmoid(out) if multilabel else torch.softmax(out, dim=1)).numpy())
        all_probs.append(np.vstack(probs))
    return np.mean(all_probs, axis=0)


@st.cache_resource(show_spinner='Scoring the RNN models on the test notes...')
def rnn_score_table(multilabel, _texts, _truth):
    '''Test scores of the RNNs, same metrics as the other tables. Multi-class: _truth = specialty names.
    Multi-label: _truth = list of label lists. Only models whose .pt file exists are included.'''
    rows = []
    for name in RNN_NAMES:
        if not os.path.exists(rnn_file(name, multilabel)):
            continue
        rnn = load_rnn(name, multilabel)
        probs = rnn_test_probs(name, multilabel, list(_texts))
        if multilabel:
            Y_true = np.array([[int(c in labels) for c in rnn['classes']] for labels in _truth])
            Y_pred = apply_threshold(probs, rnn['threshold'])
            rows.append({'model': name,
                         'f1_micro': metrics.f1_score(Y_true, Y_pred, average='micro', zero_division=0),
                         'f1_macro': metrics.f1_score(Y_true, Y_pred, average='macro', zero_division=0),
                         'subset_accuracy': metrics.accuracy_score(Y_true, Y_pred),
                         'hamming_loss': metrics.hamming_loss(Y_true, Y_pred)})
        else:
            pred = [rnn['classes'][i] for i in probs.argmax(axis=1)]
            rows.append({'model': name,
                         'accuracy': metrics.accuracy_score(_truth, pred),
                         'f1_macro': metrics.f1_score(_truth, pred, average='macro', zero_division=0),
                         'cohen_kappa': metrics.cohen_kappa_score(_truth, pred)})
    return pd.DataFrame(rows)
# ------------------------Summary generation----------------------------
def gen_file(name):
    return os.path.join(MODEL_DIR, 'rnn_generator.pt' if name == GEN_NAMES[0] else 't5_summarizer')


@st.cache_resource(show_spinner='Loading the summary notes...')
def load_summary_data():
    '''length of the lead baseline (average train summary) and the true summary of every test note'''
    train_df, test_df = gen.read_data()                  #same notes and targets as rnn_generator.py
    lead_words = int(round(np.mean([len(gen.tokenize(t)) for t in train_df['task_output']])))
    return lead_words, dict(zip(test_df['transcription'], test_df['task_output']))


@st.cache_resource(show_spinner='Loading the summary model...')
def load_generator(name):
    '''the saved RNN (weights + vocabulary) or the saved fine-tuned T5 (model + tokenizer)'''
    if name == GEN_NAMES[0]:
        bundle = torch.load(gen_file(name), map_location='cpu')
        model = gen.Seq2Seq(len(bundle['itos']), copy=bundle['copy'])
        model.load_state_dict(bundle['state_dict'])
        model.eval()
        return {'model': model, 'itos': bundle['itos'], 'vocab': {w: i for i, w in enumerate(bundle['itos'])}}
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    model = AutoModelForSeq2SeqLM.from_pretrained(gen_file(name))
    model.eval()
    return {'model': model, 'tok': AutoTokenizer.from_pretrained(gen_file(name))}


def summarize_note(name, text, lead_words):
    '''one summary for one note, with the same functions as the generation scripts'''
    if name == 'Lead baseline':
        return gen.lead_baseline([text], lead_words)[0]
    m = load_generator(name)
    if name == GEN_NAMES[0]:
        notes = gen.encode_notes([text], m['vocab'])
        return gen.generate_summaries(m['model'], notes, m['itos'], 'cpu')[0]
    sys.path.append(os.path.join(CODE_DIR, 'Transformer'))
    from t5_summarizer import summarize
    model = m['model']
    return summarize(model, m['tok'], [text], model.generation_config.length_penalty)[0]   #penalty chosen on validation


def summary_page(model_name):
    '''the page for the summary task: write a summary, and the generation test scores'''
    lead_words, references = load_summary_data()
    tab_summary, tab_scores = st.tabs(['Summarize a note', 'Test set scores'])
    with tab_summary:
        text = st.text_area('Medical transcription', key='note', height=250)
        if st.button('Summarize', type='primary'):
            if text.strip() == '':
                st.error('Please paste a transcription first.')
            else:
                summary = summarize_note(model_name, text, lead_words)
                st.subheader('Summary')
                st.write(summary)
                reference = references.get(text)          #only for an unchanged test note
                if reference:
                    ref = ' '.join(gen.tokenize(reference))
                    st.info(f'True summary: {reference}')
                    st.caption(f'ROUGE-L with the true summary: {gen.rouge_l([ref], [summary]):.3f} '
                               '(share of words in the same order, 1 = identical).')
                if model_name == 'Lead baseline':
                    st.caption(f'Lead baseline = the first {lead_words} words of the note (no training).')
    with tab_scores:
        results = pd.read_csv(os.path.join(CODE_DIR, 'Results', 'results.csv'))
        results = results[results['task'] == 'summary'][['model', 'bleu', 'meteor', 'rouge1', 'rouge2', 'rougeL']]
        st.write('Summary generation: scores on the test notes (from Results/results.csv):')
        st.dataframe(results.round(3), hide_index=True)
        st.caption('Higher is better for all five scores. Settings were chosen on validation notes, never on test.')


# ------------------------Prediction------------------------------------
def get_scores(models, model_name, text):
    '''One score per specialty for this note, highest first.'''
    if model_name in RNN_NAMES:
        return rnn_scores(model_name, text, 'label_names' in models)     # only the multi-label dict has 'label_names'
    if model_name == 'Rule-Based':
        rules = models['Rule-Based']
        scores = rules.transform([text]).toarray()[0]      # share of each specialty's keywords found
        classes = rules.classes_
    else:
        model, vectorizer = models[model_name]
        scores = model.decision_function(vectorizer.transform([text]))[0]   # SVM score per specialty
        classes = models.get('label_names', model.classes_)   # multi-label SVMs number their labels 0..20
    return pd.Series(scores, index=classes).sort_values(ascending=False)


def predict_labels(models, model_name, scores):
    '''Multi-label: every specialty whose score passes the cut-off (same rules as MultiLabelModel.py).'''
    if model_name == 'Rule-Based':
        chosen = scores[scores >= models['threshold']]
    elif model_name in RNN_NAMES:
        chosen = scores[scores >= load_rnn(model_name, True)['threshold']]  # threshold chosen on validation notes
    else:
        chosen = scores[scores > 0]                         # > 0 means "yes" for that label
    if chosen.empty:
        chosen = scores.head(1)                             # every note gets at least one label
    return list(chosen.index)


def keywords_found(rules, text):
    '''Keywords of each specialty that appear in the note (same matcher as the rule-based model).'''
    nlp = spacy.blank('en')
    matcher = rules._matcher(nlp)
    doc = nlp(text)
    found = {}
    for match_id, start, end in matcher(doc):
        found.setdefault(nlp.vocab.strings[match_id], set()).add(doc[start:end].text.lower())
    return found


def pick_random_note(test_df):
    '''Button callback: put a random test note in the text box and remember its true label.'''
    row = test_df.sample(1).iloc[0]
    st.session_state['note'] = row['transcription']
    st.session_state['sample'] = row


# ------------------------Page------------------------------------------
st.title('Medical Specialty Classifier')
st.write('Paste a medical transcription and the model predicts its medical specialty '
         '(21 classes, data: DataFog/medical-transcription-instruct) or writes a one-sentence summary.')

models, test_df, scores_df = train_models()

with st.sidebar:
    task = st.radio('Task', TASKS)
    if task == TASKS[2]:                                #summary task: its own models
        gen_ready = [n for n in GEN_NAMES if os.path.exists(gen_file(n))]
        model_name = st.radio('Model', ['Lead baseline'] + gen_ready)
    else:
        rnn_ready = [n for n in RNN_NAMES if os.path.exists(rnn_file(n, task == TASKS[1]))]
        model_name = st.radio('Model', MODEL_NAMES + rnn_ready)
    st.button('Pick a random test note', on_click=pick_random_note, args=(test_df,))
    st.caption('Test notes were not used for training.')

if task == TASKS[2]:
    summary_page(model_name)
    st.stop()                                           #the classification page below is not shown

multilabel = task == TASKS[1]
if multilabel:
    ml_models, true_labels, ml_scores_df = train_multilabel_models()
active = ml_models if multilabel else models

tab_classify, tab_results = st.tabs(['Classify a note', 'Test set scores'])

with tab_classify:
    text = st.text_area('Medical transcription', key='note', height=250)

    if st.button('Classify', type='primary'):
        if text.strip() == '':
            st.error('Please paste a transcription first.')
        else:
            scores = get_scores(active, model_name, text)
            sample = st.session_state.get('sample')
            is_test_note = sample is not None and text == sample['transcription']

            if model_name == 'Rule-Based' and scores.iloc[0] == 0:
                predicted = [active['majority']]           # no keyword found -> most common class
                st.warning('No keywords found, so the rule-based model predicts the most common class.')
            elif multilabel:
                predicted = predict_labels(active, model_name, scores)
            else:
                predicted = [scores.index[0]]

            if multilabel:
                st.subheader(f'Predicted specialties: {", ".join(predicted)}')
                # if the note is an unchanged test note, compare with all of its real labels
                true = true_labels.get(text) if is_test_note else None
                if true:
                    hits = len(set(predicted) & set(true))
                    message = f'True labels: {", ".join(true)}  ({hits} of {len(true)} found)'
                    if set(predicted) == set(true):
                        st.success(f'Exact match! {message}')
                    elif hits > 0:
                        st.warning(f'Partly right. {message}')
                    else:
                        st.error(f'Wrong. {message}')
            else:
                st.subheader(f'Predicted specialty: {predicted[0]}')
                # if the note is an unchanged test note, we can show the real label
                if is_test_note:
                    if predicted[0] == sample['medical_specialty']:
                        st.success(f'Correct! True label: {sample["medical_specialty"]}')
                    else:
                        st.error(f'Wrong. True label: {sample["medical_specialty"]}')

            st.write(f'Top {TOP_K} specialties:')
            top = scores.head(TOP_K).rename_axis('specialty').reset_index(name='score')
            st.bar_chart(top, x='specialty', y='score', horizontal=True, sort='-score')
            if model_name == 'Rule-Based':
                cut = f' A label is predicted if its score is at least {active["threshold"]} ' \
                      f'(chosen on the train notes).' if multilabel else ''
                st.caption('Score = share of the specialty\'s keywords found in the note.' + cut)
            elif model_name in RNN_NAMES:
                cut = (f' A label is predicted if its probability is at least '
                       f'{load_rnn(model_name, True)["threshold"]} (chosen on validation notes).') if multilabel else ''
                st.caption('Score = probability, averaged over 5 trained seeds.' + cut)
            else:
                cut = ' A label is predicted if its score is above 0.' if multilabel else ''
                st.caption('Score = LinearSVC decision score (higher means more sure; not a probability).' + cut)

            with st.expander('Keywords found in the note (rule-based keyword lists)'):
                found = keywords_found(active['Rule-Based'], text)
                for specialty in scores.index[:TOP_K]:
                    words = sorted(found.get(specialty, []))
                    st.write(f'**{specialty}**: {", ".join(words) if words else "none"}')

with tab_results:
    if multilabel:
        st.write(f'Multi-label: scores of the models on the {len(test_df)} test notes:')
        rnn_ml = rnn_score_table(True, list(true_labels.keys()), list(true_labels.values()))
        st.dataframe(pd.concat([ml_scores_df, rnn_ml], ignore_index=True).round(3), hide_index=True)
        st.caption('Hamming loss: lower is better.')
    else:
        st.write(f'Multi-class: scores of the models on the {len(test_df)} test notes:')
        rnn_mc = rnn_score_table(False, test_df['transcription'], test_df['medical_specialty'])
        st.dataframe(pd.concat([scores_df, rnn_mc], ignore_index=True).round(3), hide_index=True)
    st.caption('Same split and metrics as Classical/ClassicalModel.py, MultiLabelModel.py and Evaluate.py. '
               'The RNN rows are the 5-seed ensembles.')
