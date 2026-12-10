# ------------------------Libraries------------------------------------
import os
import sys
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

#shared evaluation (Code/Evaluate.py) and the RNN generator's data code (Code/RNN/rnn_generator.py)
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path += [CODE_DIR, os.path.join(CODE_DIR, 'RNN')]
import Evaluate
from Evaluate import evaluate_generation
from rnn_generator import read_data, tokenize, rouge_l   #same notes, targets, reference format and validation metric as the RNN

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(CODE_DIR, 'Models')         #same folder as the RNN models
# ----------------------------------------------------------------------
# Task: same summary task as RNN/rnn_generator.py, with a PRETRAINED encoder-decoder (T5).
# 10% of the train notes are held out as validation to choose the length penalty; the test notes are used once.
# T5 already knows English from pretraining; we only fine-tune it on our note -> summary pairs
# (class code: 13-Transformers/GenAI/ConditionalGeneration and 11-Hugging Face/18-T5.py).
# ----------------------------------------------------------------------

# ------------------------Settings--------------------------------------
MODEL_NAME = 't5-base'        #about 220M parameters ('t5-small' is about 60M); downloads on the first run
PREFIX = 'summarize: '        #T5 is told the task with a text prefix
MAX_SRC_TOKENS = 512          #T5 reads at most 512 tokens of the note
MAX_TGT_TOKENS = 64           #summaries are short
EPOCHS = 5
LR = 3e-4                     #T5 is usually fine-tuned with a higher learning rate than BERT
BATCH_SIZE = 8
LENGTH_PENALTIES = [0.6, 0.8, 1.0]   #beam search: below 1 prefers shorter summaries; the best is chosen on validation
SAVE_RESULTS = False          #True only for the final run, so a row is added to the SHARED results.csv
SAVE_MODELS = False           #True = also save the fine-tuned model for the Streamlit app (Code/Models/)

Evaluate.RESULTS_FILE = (os.path.join(CODE_DIR, 'Results', 'results.csv') if SAVE_RESULTS
                         else os.path.join(OUT_DIR, 'scratch_results.csv'))


def summarize(model, tok, notes, length_penalty):
    '''one summary per note (beam search, no repeated 3-word phrases), in the scoring format.
    Also used by the Streamlit app (App/app.py).'''
    texts = [PREFIX + t for t in notes]
    generated = []
    for start in range(0, len(texts), 16):
        enc = tok(texts[start:start + 16], max_length=MAX_SRC_TOKENS, truncation=True, padding=True,
                  return_tensors='pt').to(model.device)
        with torch.no_grad():
            out = model.generate(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'],
                                 num_beams=4, no_repeat_ngram_size=3, max_new_tokens=MAX_TGT_TOKENS,
                                 length_penalty=length_penalty)
        generated += tok.batch_decode(out, skip_special_tokens=True)
    return [' '.join(tokenize(g)) for g in generated]        #lowercase words and numbers, like the RNN


def main():
    torch.manual_seed(42)
    train_df, test_df = read_data()
    #same 10% validation split as the RNN generator
    tr_idx, val_idx = train_test_split(np.arange(len(train_df)), test_size=0.1, random_state=42)
    val_df, train_df = train_df.iloc[val_idx].reset_index(drop=True), train_df.iloc[tr_idx].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # 1. text -> token ids (inputs = prefix + note, labels = summary)
    def prep(batch):
        enc = tok([PREFIX + t for t in batch['transcription']], max_length=MAX_SRC_TOKENS, truncation=True)
        enc['labels'] = tok(text_target=batch['task_output'], max_length=MAX_TGT_TOKENS,
                            truncation=True)['input_ids']
        return enc
    train_ds = Dataset.from_pandas(train_df).map(prep, batched=True, remove_columns=list(train_df.columns))

    # 2. fine-tune; the collator pads each batch and sets padded label positions to -100 (ignored by the loss)
    args = Seq2SeqTrainingArguments(output_dir=os.path.join(OUT_DIR, 't5_checkpoints'), learning_rate=LR,
                                    num_train_epochs=EPOCHS, per_device_train_batch_size=BATCH_SIZE,
                                    save_strategy='no', logging_steps=50, report_to='none', seed=42)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds,
                             data_collator=DataCollatorForSeq2Seq(tok, model=model))
    trainer.train()
    model.eval()

    # 3. choose the length penalty on the VALIDATION notes
    val_refs = [' '.join(tokenize(t)) for t in val_df['task_output']]
    val_scores = {lp: rouge_l(val_refs, summarize(model, tok, val_df['transcription'], lp)) for lp in LENGTH_PENALTIES}
    for lp, score in val_scores.items():
        print(f'length penalty {lp}: validation ROUGE-L {score:.4f}')
    best_lp = max(val_scores, key=val_scores.get)
    print(f'chosen length penalty (on validation): {best_lp}')

    # 4. score the TEST notes once, with the chosen setting
    references = [' '.join(tokenize(t)) for t in test_df['task_output']]
    predictions = summarize(model, tok, test_df['transcription'], best_lp)
    print(f'average length (words): reference {sum(len(r.split()) for r in references) / len(references):.1f}'
          f'  |  generated {sum(len(p.split()) for p in predictions) / len(predictions):.1f}')
    for i in range(3):
        print(f'\nREFERENCE: {references[i]}\nGENERATED: {predictions[i]}')
    evaluate_generation(references, predictions,
                        model_name=f'{MODEL_NAME} fine-tuned (length penalty {best_lp})', task='summary')

    if SAVE_MODELS:                                       #for the Streamlit app
        model.generation_config.num_beams = 4             #beam search settings are saved with the model
        model.generation_config.length_penalty = best_lp  #the app reuses the penalty chosen on validation
        model.save_pretrained(os.path.join(MODEL_DIR, 't5_summarizer'))
        tok.save_pretrained(os.path.join(MODEL_DIR, 't5_summarizer'))
        print(f'saved model to {MODEL_DIR}')


if __name__ == '__main__':
    main()
