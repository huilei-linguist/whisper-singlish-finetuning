# Whisper-Singlish-Finetuning project
## Part 1 -- Fine-tuning Whisper-base on Singapore English (NSC TTS subset)

This project fine-tunes Whisper-base on a small Singapore English (Singlish / SG-EN) dataset extracted from the IMDA National Speech Corpus (TTS subset). It is part of a structured 20-week ML preparation plan focusing on ASR, robustness testing, and LLM interpretability.

### Dataset

Source: IMDA National Speech Corpus (TTS subset, re-hosted on HuggingFace via mesolitica/IMDA-TTS).

Speaker: One female speaker (FEMALE_01).

Audio: ~2 hours of 16 kHz WAV recordings (clean, read speech).

Transcripts: From texts.json.

Splits: Train/Validation/Test = 80%/10%/10%.

Dataset audio files are not included in this repository due to licensing and size constraints.

### Model & Training Setup

Base model: openai/whisper-base

Task: English transcription

### Training:
  Learning rate: 1e-5
  
  Batch size: 8
  
  Epochs: 3
  
  Weight decay: 0.0
  
  FP16 training
  
  Full-model fine-tuning (encoder + decoder)


### Evaluation:
Metric: Word Error Rate (WER)

Decoding: greedy decoding with fixed parameters (canonical settings used for both models)

Custom preprocessing, metrics (WER), and data collator implemented in Python.

### Results (WER)

| Model                     | Validation WER | Test WER   |
| ------------------------- | -------------- | ---------- |
| **Baseline Whisper-base** | 0.1483         | 0.0580     |
| **Fine-tuned model**      | **0.0381**     | **0.0439** |


### Relative improvements:

Validation: ~74% reduction in word errors

Test: ~24% reduction

### Interpretation

Fine-tuning Whisper on even a small (2-hour) Singapore English dataset yields substantial accent adaptation, especially on validation samples where baseline Whisper struggled more with vowel quality and prosodic patterns.
Test improvements are more modest because baseline Whisper already performs strongly on clean, single-speaker read speech.


## Part 2 -- Evaluation and analysis

The second part of the project evaluates and interprets domain adaptation of Whisper-base for Singlish-accented English speech. Starting from a fine-tuned checkpoint trained on ~2 hours of Singlish audio, we focus on evaluation consolidation, error analysis, and robustness sanity checks.

### Data

Subset duration: ~2 hours

Splits: Train 908/Val 113/Test 114 utterances

Note: Audio/transcripts are not included in this repo.

### Model
Baseline: openai/whisper-base

Fine-tuned: Whisper-base fine-tuned on the dataset subset

Tokenizer/processor family verified consistent across baseline and fine-tuned evaluation

### Evaluation
Metric: Word Error Rate (WER)

Decoding: greedy decoding with fixed parameters (canonical settings used for both models)

### Results
| Model                    | Val WER | Test WER |
| ------------------------ | ------- | -------- |
| Whisper-base (zero-shot) | 0.0977  | 0.0580   |
| Fine-tuned Whisper-base  | 0.0381  | 0.0439   |

### Error analysis (Test set)

Aggregate edit stats (baseline --> fine-tunded):

Substitutions: 68 --> 52

Deletions: 6 --> 3

Insertions: 4 --> 4

Qualitative inspection shows many improvements are phonetically plausible substitutions and occasional restoration of dropped function words, with no increase in insertion/hallucination behavior.

### Robustness sanity check (utterance length)
Split by median duration:

Short: 0.0827 --> 0.0433

Long: 0.0431 --> 0.0443

Improvements are concentrated in short utterances; performance on longer utterances remains stable within expected sampling variability.

## Repository contents
src/analysis_utils.py: reusab;e evaluation utilities (loading preds, edit stats, corpus WER, merges)

notebooks/: (1) fine-tune, (2) eval, (3) error analysis

## How to reproduce
1. Prepare data locally
2. Run 01_finetune_whisper.ipynb
3. Run 02_eval_wer.ipynb
4. Run 03_error)analysis.ipynb

## Limitations
Small test set (n = 114) limits statistical power; results are best interpreted as directional with supporting qualitative analysis


