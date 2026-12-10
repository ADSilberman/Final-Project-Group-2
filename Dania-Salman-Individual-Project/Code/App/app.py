# ------------------------Libraries------------------------------------
import os
import sys
import pandas as pd
import spacy
import streamlit as st
from sklearn import metrics

# the models are defined in Code/Classical/ClassicalModel.py and MultiLabelModel.py, so we reuse them from there
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(CODE_DIR, 'Classical'))
import ClassicalModel as cm
import MultiLabelModel as ml

# ----------------------------------------------------------------------
# Streamlit demo for the medical specialty classification task (Group 2).
# Base app (multi-class demo) written by Alexander D. Silberman. My part (Dania Salman): the multi-label
# mode - train_multilabel_models(), predict_labels(), the Task switch and the multi-label results.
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
# ----------------------------------------------------------------------

TASKS = ['Multi-class (one specialty)', 'Multi-label (all fitting specialties)']
MODEL_NAMES = ['TF-IDF + LinearSVC', 'Hybrid (Rules + TF-IDF + LinearSVC)', 'Rule-Based']
TOP_K = 5        # how many specialties to show in the chart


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


# ------------------------Prediction------------------------------------
def get_scores(models, model_name, text):
    '''One score per specialty for this note, highest first.'''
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
         '(21 classes, data: DataFog/medical-transcription-instruct).')

models, test_df, scores_df = train_models()

with st.sidebar:
    task = st.radio('Task', TASKS)
    model_name = st.radio('Model', MODEL_NAMES)
    st.button('Pick a random test note', on_click=pick_random_note, args=(test_df,))
    st.caption('Test notes were not used for training.')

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
            else:
                cut = ' A label is predicted if its score is above 0.' if multilabel else ''
                st.caption('Score = LinearSVC decision score (higher means more sure; not a probability).' + cut)

            with st.expander('Keywords found in the note (rule-based keyword lists)'):
                found = keywords_found(active['Rule-Based'], text)
                for specialty in scores.index[:TOP_K]:
                    words = sorted(found.get(specialty, []))
                    st.write(f'**{specialty}**: {", ".join(words) if words else "none"}')

with tab_results:
    st.write(f'Multi-class: scores of the three models on the {len(test_df)} test notes:')
    st.dataframe(scores_df.round(3), hide_index=True)
    if multilabel:
        st.write('Multi-label: scores on the same test notes:')
        st.dataframe(ml_scores_df.round(3), hide_index=True)
        st.caption('Hamming loss: lower is better.')
    else:
        st.caption('Choose the multi-label task in the sidebar to also see its scores.')
    st.caption('Same split and metrics as Classical/ClassicalModel.py, MultiLabelModel.py and Evaluate.py.')
