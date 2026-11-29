import os
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

'''
Shared Data preparation for the NLP final project (Group 2).
Run once:  python DataPrep.py
Creates:   Data/train.csv  and  Data/test.csv

Each file has ALL notes and ALL task rows (instruction + task_output), one row per note per task.
The split is done by note (transcription), so all tasks of a note are on the same side.

medical_specialty = the ONE specialty label used for classification.
It is EMPTY for notes with no label that has enough notes (MIN_SAMPLES_PER_CLASS).
all_labels = EVERY label the note is listed under, joined by '|' (e.g. 'Orthopedic|Surgery'), including
document types such as 'Discharge Summary' and labels with fewer than MIN_SAMPLES_PER_CLASS notes.

How to use:
    train = pd.read_csv('Data/train.csv')

    # generation (all notes), e.g. summaries
    summ = train[train['instruction'].str.contains('summar', case=False)]

    # classification (labelled notes only, one row per note)
    clf = train.dropna(subset=['medical_specialty']).drop_duplicates(subset='transcription')
    y = clf['medical_specialty']                       # single label
    label_sets = clf['all_labels'].str.split('|')      # every label, e.g. for multi-label work
'''

# ----------------------------- settings (agree on these as a team) -----------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
MIN_SAMPLES_PER_CLASS = 50          # labels with fewer notes are not used as medical_specialty

# These labels describe a document type, not a medical specialty
DOC_LABELS = ['SOAP / Chart / Progress Notes', 'Discharge Summary', 'Consult - History and Phy.',
                'Office Notes', 'Letters', 'IME-QME-Work Comp etc.', 'Emergency Room Reports']

# Broad catch-all labels: only used when a note has no more specific label
GENERIC = ['Surgery', 'General Medicine']

KEEP_COLUMNS = ['sample_name', 'instruction', 'task_output', 'transcription', 'description',
                'medical_specialty', 'keywords', 'derived_keywords', 'transcription_length', 'normalized_length',
                'complexity_score']

OUT_DIR = 'Data'

# ----------------------------- 1. load -----------------------------
df = load_dataset('DataFog/medical-transcription-instruct')['train'].to_pandas() # only split available; contains all the data
print(f'raw rows: {df.shape[0]}')

# ----------------------------- 2. clean -----------------------------
df = df[KEEP_COLUMNS]
df = df.dropna(subset=['transcription'])

df['transcription'] = df['transcription'].str.strip()
df['medical_specialty'] = df['medical_specialty'].str.strip()
df = df[df['transcription'] != '']
df = df.drop_duplicates().reset_index(drop=True)      # remove exact duplicate rows only
print(f'unique notes: {df["transcription"].nunique()}')

# ----------------------------- 3. labels per note -----------------------------
# Most notes are listed under several labels (e.g. Orthopedic and Surgery), and some labels are document
# types (e.g. Discharge Summary). all_labels keeps every one of them. For single-label classification each
# note also gets ONE label in medical_specialty (the same text with two labels makes F1/Kappa unfair).
# Rule for choosing it:
#  1. only labels with >= MIN_SAMPLES_PER_CLASS notes are candidates (too few examples to learn from or
#     test fairly). This is checked BEFORE choosing, so a small label never takes a note away from a big
#     one and leaves it with no label.
#  2. among a note's candidates, prefer the smaller class, i.e. the more specific label (Orthopedic over
#     Surgery); this also reduces class imbalance
#  3. any remaining tie keeps the dataset order (kind='stable')
#  4. a label chosen for fewer than MIN_SAMPLES_PER_CLASS notes stops being a candidate and its notes are
#     re-labelled from their other candidates (repeat until every class has enough notes)
# These filters only affect medical_specialty. Every note stays in the Data for generation.
labels = df[['transcription', 'medical_specialty']].drop_duplicates()          # one row per (note, label)
all_labels = labels.groupby('transcription')['medical_specialty'].agg(lambda s: '|'.join(sorted(s)))
note_counts = labels.groupby('medical_specialty')['transcription'].nunique()   # notes per label
labels['_size'] = labels['medical_specialty'].map(note_counts)

def choose_labels(candidates):
    '''Each note's smallest candidate label (rules 2-3), plus how many notes each label was chosen for.'''
    chosen = candidates.sort_values('_size', kind='stable').drop_duplicates(subset='transcription')
    return chosen, chosen['medical_specialty'].value_counts()


candidates = labels[labels['_size'] >= MIN_SAMPLES_PER_CLASS]
chosen, counts = choose_labels(candidates)
while (counts < MIN_SAMPLES_PER_CLASS).any():                       # rule 4
    too_small = counts[counts < MIN_SAMPLES_PER_CLASS].index
    candidates = candidates[~candidates['medical_specialty'].isin(too_small)]
    chosen, counts = choose_labels(candidates)

# ----------------------------- 4. one row per note per task -----------------------------
# a note listed under k labels had every task k times -> keep one copy of each task,
# preferring the copy from the chosen label
chosen_map = dict(zip(chosen['transcription'], chosen['medical_specialty']))
df['_label'] = df['transcription'].map(chosen_map)                  # NaN if the note has no label
df['_is_chosen'] = df['medical_specialty'] == df['_label']
df = (df.sort_values('_is_chosen', ascending=False, kind='stable')
        .drop_duplicates(subset=['transcription', 'instruction']))

df['medical_specialty'] = df['_label']                              # the single classification label
df['all_labels'] = df['transcription'].map(all_labels)
df = df.drop(columns=['_label', '_is_chosen']).sort_index().reset_index(drop=True)

notes = df.drop_duplicates(subset='transcription')
print(f'rows: {df.shape[0]}  |  notes: {notes.shape[0]}  |  '
      f'notes with a single label: {notes["medical_specialty"].notna().sum()}')
print(f'number of single-label classes: {notes["medical_specialty"].nunique()}  |  '
      f'distinct labels in all_labels: {notes["all_labels"].str.split("|").explode().nunique()}  |  '
      f'labels per note: {notes["all_labels"].str.count("[|]").add(1).value_counts().sort_index().to_dict()}')
print(notes['medical_specialty'].value_counts())
print(df['instruction'].value_counts().head(10))

# ----------------------------- 5. extra label for the length task -----------------------------
# 1 = longer than average, 0 = shorter (average over unique notes)
avg_len = notes['transcription_length'].mean()
df['is_long'] = (df['transcription_length'] > avg_len).astype(int)

# ----------------------------- 6. split by note -----------------------------
# stratify by the single label so every class is in train and test; unlabelled notes form their own group
strata = notes['medical_specialty'].fillna('NO_LABEL')
train_notes, test_notes = train_test_split(notes['transcription'], test_size=TEST_SIZE,
                                           random_state=RANDOM_STATE, stratify=strata)

train_df = df[df['transcription'].isin(set(train_notes))].reset_index(drop=True)
test_df = df[df['transcription'].isin(set(test_notes))].reset_index(drop=True)

print(f'shape of train Data is {train_df.shape}  ({train_df["transcription"].nunique()} notes)')
print(f'shape of test Data is {test_df.shape}  ({test_df["transcription"].nunique()} notes)')

# ----------------------------- 7. save -----------------------------
os.makedirs(OUT_DIR, exist_ok=True)
train_df.to_csv(os.path.join(OUT_DIR, 'train.csv'), index=False)
test_df.to_csv(os.path.join(OUT_DIR, 'test.csv'), index=False)
print(f'saved to {OUT_DIR}/train.csv and {OUT_DIR}/test.csv')