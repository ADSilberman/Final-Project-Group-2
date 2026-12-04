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

Scores of every run are saved to `Results/results.csv`.

### Files

- `DataPrep.py` – shared data cleaning and train/test split
- `Evaluate.py` – shared evaluation metrics; saves results to `Results/results.csv`
- `Classical/DataExploration.py` – optional quick look at the raw dataset
- `Classical/ClassicalModel.py` – multi-class rule-based, classical and hybrid models
- `Classical/MultiLabelModel.py` – multi-label rule-based, Linear SVC and hybrid models
- `Classical/keywords*.json` – final keyword lists used by the rule-based models