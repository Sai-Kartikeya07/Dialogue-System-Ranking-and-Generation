# Multi-Turn Dialogue Response Selection and Generation

A prototype conversational AI system built on the **Cornell Movie Dialog Corpus**, combining response **ranking** and response **generation** into a single pipeline.

## Overview

This project explores two complementary approaches to building a dialogue system:

1. **Response Ranking** — a DistilBERT-based binary classifier that scores how well a candidate response fits a given conversational context.
2. **Response Generation** — a fine-tuned BART model that generates candidate responses directly from context, which are then re-ranked by the ranking model to select the best output.

The two models work together in a **generate-then-rank** pipeline: BART proposes multiple candidate replies, and the DistilBERT ranker picks the most contextually appropriate one.

## Features

- End-to-end data pipeline for parsing and structuring the Cornell Movie Dialog Corpus into multi-turn conversation contexts
- Negative sampling strategy for training a contrastive response ranker
- Fine-tuning of `distilbert-base-uncased` for context/response relevance classification
- Fine-tuning of `facebook/bart-base` for conditional response generation
- Automatic evaluation using BLEU (1/2/4) and ROUGE (1/2/L) for generation quality
- Classification metrics (accuracy, ROC-AUC, precision, recall, F1) for ranking quality

## Architecture

```
                ┌────────────────────┐
 Conversation → │  Context Builder    │
    History     │  (last N turns)     │
                └─────────┬───────────┘
                          │
              ┌───────────┴────────────┐
              ▼                        ▼
     ┌─────────────────┐     ┌──────────────────────┐
     │  BART Generator   │     │  DistilBERT Ranker    │
     │ (candidate replies)│───▶│ (scores each candidate)│
     └─────────────────┘     └───────────┬──────────┘
                                          ▼
                                  Best Response Selected
```

## Dataset

- **Source:** [Cornell Movie Dialog Corpus](https://convokit.cornell.edu/documentation/movie.html)
- **Format:** ConvoKit `utterances.jsonl`
- **Preprocessing:**
  - Conversations reconstructed from utterance reply-chains
  - Context windows of up to 3 prior turns, joined with an `[EOT]` (end-of-turn) separator
  - Negative response sampling for ranker training (3 negatives per positive example)

> **Note:** The dataset is not included in this repository. Download the Cornell Movie Dialog Corpus separately and update the file path in the notebook before running.

## Models

| Component | Base Model | Task |
|---|---|---|
| Ranker | `distilbert-base-uncased` | Binary sequence classification (context, response) → relevance score |
| Generator | `facebook/bart-base` | Sequence-to-sequence response generation |

### Ranker Training Config
- Max sequence length: 256
- Batch size: 32
- Epochs: 4
- Learning rate: 2e-5
- Warmup ratio: 0.1
- Mixed-precision (AMP) training

### Generator Training Config
- Max source length: 128 / max target length: 64
- Batch size: 16
- Epochs: 5
- Learning rate: 3e-5
- Number of generated candidates per context: 5

## Evaluation

- **Generation quality:** BLEU-1, BLEU-2, BLEU-4, ROUGE-1, ROUGE-2, ROUGE-L
- **Ranking quality:** Accuracy, ROC-AUC, Precision, Recall, F1

## Requirements

```
torch
transformers
scikit-learn
nltk
rouge_score
tqdm
numpy
```

## Usage

1. Download the Cornell Movie Dialog Corpus and place `utterances.jsonl` in a local directory.
2. Update the dataset and checkpoint paths in the notebook's configuration cells.
3. Run the notebook top-to-bottom:
   - **Section 1:** Environment setup
   - **Section 2:** Data loading and conversation reconstruction
   - **Section 3:** Train the DistilBERT response ranker
   - **Section 4:** Fine-tune the BART response generator
   - **Section 5:** Run the combined generate-and-rank pipeline
   - **Section 6:** Evaluate with BLEU/ROUGE and classification metrics

## Project Structure

```
.
├── dialogue_system.ipynb   # Main notebook (data prep, training, evaluation)
└── README.md
```

## Status

This is a research prototype developed for coursework/experimentation purposes. Model checkpoints and dataset are not bundled with the repository and must be sourced/trained independently.

## License

Specify a license (e.g., MIT) if you intend to share this project publicly.
