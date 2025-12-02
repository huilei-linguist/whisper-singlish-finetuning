# whisper-singlish-finetuning
Fine-tuning Whisper-base on Singapore English (NSC TTS subset)

This project fine-tunes Whisper-base on a small Singapore English (Singlish / SG-EN) dataset extracted from the IMDA National Speech Corpus (TTS subset). It is part of a structured 20-week ML preparation plan focusing on ASR, robustness testing, and LLM interpretability.

Dataset
Source: IMDA National Speech Corpus (TTS subset, re-hosted on HuggingFace via mesolitica/IMDA-TTS).
Speaker: One female speaker (FEMALE_01).
Audio: ~2 hours of 16 kHz WAV recordings (clean, read speech).
Transcripts: From texts.json.
Splits: Train/Validation/Test = 80%/10%/10%.
Dataset audio files are not included in this repository due to licensing and size constraints.

Model & Training Setup
Base model: openai/whisper-base
Task: English transcription
Training:
  Learning rate: 1e-5
  Batch size: 8
  Epochs: 3
  Weight decay: 0.0
  FP16 training
  Full-model fine-tuning (encoder + decoder)
Custom preprocessing, metrics (WER), and data collator implemented in Python.

Results (WER)
| Model                     | Validation WER | Test WER   |
| ------------------------- | -------------- | ---------- |
| **Baseline Whisper-base** | 0.1483         | 0.0580     |
| **Fine-tuned model**      | **0.0381**     | **0.0439** |


Relative improvements:
Validation: ~74% reduction in word errors
Test: ~24% reduction

Interpretation
Fine-tuning Whisper on even a small (2-hour) Singapore English dataset yields substantial accent adaptation, especially on validation samples where baseline Whisper struggled more with vowel quality and prosodic patterns.
Test improvements are more modest because baseline Whisper already performs strongly on clean, single-speaker read speech.

Repository structure
whisper-singlish-finetuning/
│
├── README.md                  <- This file
├── whisper_singlish_week5.ipynb
└── (future) experiments/
