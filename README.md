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

#### For text generation (summaries)
1. `python RNN/rnn_generator.py` – lead baseline and the GRU Seq2Seq summary generator with attention. Set `COPY = True` (default) for the copy mechanism, `False` without it. Uses code from `rnn_classifier.py`, so keep both in the same folder.
2. `python Transformer/t5_summarizer.py` – fine-tunes t5-base on the same notes and picks the length penalty on a validation split. Downloads the model from Hugging Face on the first run; a GPU is strongly recommended. Uses code from `RNN/rnn_generator.py`.

Both generation scripts print a validation ROUGE-L (10% of the train notes) for comparing settings; the test scores are only for the final results.

A GPU is much faster but not required. The RNN and generation scripts only add rows to `Results/results.csv` when `SAVE_RESULTS = True` is set at the top of the script.
Scores of every run are saved to `Results/results.csv`.

#### Demo app (Streamlit)
1. `streamlit run App/app.py` – opens a web page where you paste a transcription (or pick a random test note) and see the specialty predicted by the rule-based, TF-IDF + Linear SVC or hybrid model, the top scores, and the keywords found. It trains the models from `ClassicalModel.py` when it starts (about 20 seconds). On the AWS box use `python3 -m streamlit run App/app.py --server.port 8888`.
2. The **Summary generation** task in the sidebar writes a one-sentence summary with the lead baseline, the GRU Seq2Seq + copy model or the fine-tuned T5. For a test note it also shows the true summary and its ROUGE-L. To use the two trained models, create their files once: set `SAVE_MODELS = True` in `RNN/rnn_generator.py` (with `COPY = True`) and `Transformer/t5_summarizer.py`, run both scripts, then set it back to `False`. The files are saved to `Models/` (not committed). The app lists each model only when its file exists.
3. To use the RNNs in the Streamlit app (`App/app.py`), create the model files once. Set `SAVE_MODELS = True` in `RNN/rnn_classifier.py` and `RNN/rnn_multiclass.py`, run both scripts, then set it back to `False`. The files are saved to `Models/` (not committed, about 120 MB). The app lists BiGRU and BiLSTM only when these files exist.

### Files

- `DataPrep.py` – shared data cleaning and train/test split
- `Evaluate.py` – shared evaluation metrics; saves results to `Results/results.csv`
- `Classical/DataExploration.py` – optional quick look at the raw dataset
- `Classical/ClassicalModel.py` – multi-class rule-based, classical and hybrid models
- `Classical/MultiLabelModel.py` – multi-label rule-based, Linear SVC and hybrid models
- `Classical/keywords*.json` – final keyword lists used by the rule-based models
- `RNN/rnn_classifier.py` – multi-label BiGRU / BiLSTM models; also holds the shared code (vocabulary, padding, model classes)
- `RNN/rnn_multiclass.py` – multi-class BiGRU / BiLSTM models (softmax, class weights, per-seed vocabulary, 5-seed ensemble)
- `RNN/rnn_generator.py` – summary generation: lead baseline and GRU Seq2Seq with attention and an optional copy (pointer-generator) mechanism
- `Transformer/t5_summarizer.py` – summary generation with fine-tuned t5-base (length penalty chosen on validation)
- `App/app.py` – Streamlit demo: multi-class and multi-label classification, and summary generation
