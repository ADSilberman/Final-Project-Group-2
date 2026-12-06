# Final-Project-Group-2
GWU DATS 6312 Final Project Group 2

## Setup
```bash
pip install -r requirements.txt
```

### How to run (from the `Code/` folder)

1. `python DataPrep.py` – downloads and cleans the dataset, and saves the train/test split to `Data/`.

#### For Rule-based and Classical NLP (specialty classification)
1. `python Classical/ClassicalModel.py` – trains and evaluates the multi-class models (rule-based, TF-IDF + Linear SVC, hybrid).
2. `python Classical/MultiLabelModel.py` – trains and evaluates the multi-label models. Uses code from `ClassicalModel.py`, so keep both in the same folder.


#### For RNN text classification (specialty classification)
1. `python RNN/rnn_classifier.py` – trains and evaluates the BiGRU and BiLSTM multi-label models.
2. `python RNN/rnn_multiclass.py` – trains and evaluates the BiGRU and BiLSTM multi-class models (5-seed ensemble). Uses code from `rnn_classifier.py`, so keep both in the same folder.

A GPU is much faster but not required. Both scripts only add rows to `Results/results.csv` when `SAVE_RESULTS = True` is set at the top of the script.
Scores of every run are saved to `Results/results.csv`.

#### Demo app (Streamlit)
1. `streamlit run App/app.py` – opens a web page where you paste a transcription (or pick a random test note) and see the specialty predicted by the rule-based, TF-IDF + Linear SVC or hybrid model, the top scores, and the keywords found. It trains the models from `ClassicalModel.py` when it starts (about 20 seconds). On the AWS box use `python3 -m streamlit run App/app.py --server.port 8888`.

### Files

- `DataPrep.py` – shared data cleaning and train/test split
- `Evaluate.py` – shared evaluation metrics; saves results to `Results/results.csv`
- `Classical/DataExploration.py` – optional quick look at the raw dataset
- `Classical/ClassicalModel.py` – multi-class rule-based, classical and hybrid models
- `Classical/MultiLabelModel.py` – multi-label rule-based, Linear SVC and hybrid models
- `Classical/keywords*.json` – final keyword lists used by the rule-based models
- `RNN/rnn_classifier.py` – multi-label BiGRU / BiLSTM models; also holds the shared code (vocabulary, padding, model classes)
- `RNN/rnn_multiclass.py` – multi-class BiGRU / BiLSTM models (softmax, class weights, per-seed vocabulary, 5-seed ensemble)
- `App/app.py` – Streamlit demo of the multi-class models
