# ------------------------Libraries------------------------------------
import os
import sys
import pandas as pd
import spacy
import streamlit as st
from sklearn import metrics

# the models are defined in Code/Classical/ClassicalModel.py, so we reuse them from there
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(CODE_DIR, 'Classical'))
import ClassicalModel as cm

# ----------------------------------------------------------------------
# Streamlit demo for the medical specialty classification task (Group 2).
# Run from the Code/ folder (after python DataPrep.py):
#     streamlit run App/app.py
#     python3 -m streamlit run App/app.py --server.port 8888     (on the AWS box)
#
# When the app starts it trains the three multi-class models from ClassicalModel.py on the
# train notes (about 20 seconds; st.cache_resource makes this happen only once):
#   1. Rule-based : keyword lists per specialty
#   2. Classical  : TF-IDF + LinearSVC
#   3. Hybrid     : rule scores + TF-IDF + LinearSVC
# Then you paste a transcription (or pick a random test note) and see the predicted specialty,
# the top scores, and which keywords were found in the note.
# ----------------------------------------------------------------------

MODEL_NAMES = ['TF-IDF + LinearSVC', 'Hybrid (Rules + TF-IDF + LinearSVC)', 'Rule-Based']
TOP_K = 5        # how many specialties to show in the chart


# ------------------------Training (runs once)--------------------------
@st.cache_resource(show_spinner='Training the models (first run only, about 20 seconds)...')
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
        classes = model.classes_
    return pd.Series(scores, index=classes).sort_values(ascending=False)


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
    model_name = st.radio('Model', MODEL_NAMES)
    st.button('Pick a random test note', on_click=pick_random_note, args=(test_df,))
    st.caption('Test notes were not used for training.')

tab_classify, tab_results = st.tabs(['Classify a note', 'Test set scores'])

with tab_classify:
    text = st.text_area('Medical transcription', key='note', height=250)

    if st.button('Classify', type='primary'):
        if text.strip() == '':
            st.error('Please paste a transcription first.')
        else:
            scores = get_scores(models, model_name, text)
            prediction = scores.index[0]
            if model_name == 'Rule-Based' and scores.iloc[0] == 0:
                prediction = models['majority']           # no keyword found -> most common class
                st.warning('No keywords found, so the rule-based model predicts the most common class.')

            st.subheader(f'Predicted specialty: {prediction}')

            # if the note is an unchanged test note, we can show the real label
            sample = st.session_state.get('sample')
            if sample is not None and text == sample['transcription']:
                if prediction == sample['medical_specialty']:
                    st.success(f'Correct! True label: {sample["medical_specialty"]}')
                else:
                    st.error(f'Wrong. True label: {sample["medical_specialty"]}')

            st.write(f'Top {TOP_K} specialties:')
            top = scores.head(TOP_K).rename_axis('specialty').reset_index(name='score')
            st.bar_chart(top, x='specialty', y='score', horizontal=True, sort='-score')
            if model_name == 'Rule-Based':
                st.caption('Score = share of the specialty\'s keywords found in the note.')
            else:
                st.caption('Score = LinearSVC decision score (higher means more sure; not a probability).')

            with st.expander('Keywords found in the note (rule-based keyword lists)'):
                found = keywords_found(models['Rule-Based'], text)
                for specialty in scores.index[:TOP_K]:
                    words = sorted(found.get(specialty, []))
                    st.write(f'**{specialty}**: {", ".join(words) if words else "none"}')

with tab_results:
    st.write(f'Scores of the three models on the {len(test_df)} test notes:')
    st.dataframe(scores_df.round(3), hide_index=True)
    st.caption('Same split and metrics as Classical/ClassicalModel.py and Evaluate.py.')
