# ------------------------Libraries------------------------------------
import os
import sys
import torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

#shared evaluation (Code/Evaluate.py) and the RNN generator's data code (Code/RNN/rnn_generator.py)
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path += [CODE_DIR, os.path.join(CODE_DIR, 'RNN')]
import Evaluate
from Evaluate import evaluate_generation
from rnn_generator import read_data, tokenize      #same notes, same targets, same reference format as the RNN

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
# ----------------------------------------------------------------------
# Task: same summary task as RNN/rnn_generator.py, with a PRETRAINED encoder-decoder (T5-base).
# T5 already knows English from pretraining; we only fine-tune it on our note -> summary pairs
# (class code: 13-Transformers/GenAI/ConditionalGeneration and 11-Hugging Face/18-T5.py).
# ----------------------------------------------------------------------

# ------------------------Settings--------------------------------------
MODEL_NAME = 't5-base'       #about 220M parameters; downloads from Hugging Face on the first run
PREFIX = 'summarize: '        #T5 is told the task with a text prefix
MAX_SRC_TOKENS = 512          #T5 reads at most 512 tokens of the note
MAX_TGT_TOKENS = 64           #summaries are short
EPOCHS = 5
LR = 3e-4                     #T5 is usually fine-tuned with a higher learning rate than BERT
BATCH_SIZE = 8
LENGTH_PENALTY = 0.6          #beam search: below 1 prefers shorter summaries, above 1 longer (1 = neutral)
SAVE_RESULTS = False          #True only for the final run, so a row is added to the SHARED results.csv

Evaluate.RESULTS_FILE = (os.path.join(CODE_DIR, 'Results', 'results.csv') if SAVE_RESULTS
                         else os.path.join(OUT_DIR, 'scratch_results.csv'))


def main():
    torch.manual_seed(42)
    train_df, test_df = read_data()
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

    # 3. write a summary for every test note (beam search, no repeated 3-word phrases)
    model.eval()
    texts = [PREFIX + t for t in test_df['transcription']]
    generated = []
    for start in range(0, len(texts), 16):
        enc = tok(texts[start:start + 16], max_length=MAX_SRC_TOKENS, truncation=True, padding=True,
                  return_tensors='pt').to(model.device)
        with torch.no_grad():
            out = model.generate(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'],
                                 num_beams=4, no_repeat_ngram_size=3, max_new_tokens=MAX_TGT_TOKENS,
                                 length_penalty=LENGTH_PENALTY)
        generated += tok.batch_decode(out, skip_special_tokens=True)

    # 4. score exactly like the RNN: lowercase words and numbers, no punctuation
    references = [' '.join(tokenize(t)) for t in test_df['task_output']]
    predictions = [' '.join(tokenize(g)) for g in generated]
    print(f'average length (words): reference {sum(len(r.split()) for r in references) / len(references):.1f}'
          f'  |  generated {sum(len(p.split()) for p in predictions) / len(predictions):.1f}')
    for i in range(3):
        print(f'\nREFERENCE: {references[i]}\nGENERATED: {predictions[i]}')
    evaluate_generation(references, predictions, model_name=f'{MODEL_NAME} fine-tuned (length penalty {LENGTH_PENALTY})', task='summary')

    if SAVE_RESULTS:                                      #for the Streamlit demo
        model.save_pretrained(os.path.join(OUT_DIR, 't5_summarizer'))
        tok.save_pretrained(os.path.join(OUT_DIR, 't5_summarizer'))


if __name__ == '__main__':
    main()
