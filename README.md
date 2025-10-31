# Advanced Memory-Augmented QA Model (HotpotQA)

This repository implements an Advanced Memory-Augmented Neural Network (MANN) for multi-hop question answering on the HotpotQA (distractor) dataset. The model integrates BERT embeddings, LSTM reasoning, and a Neural Turing Machine (NTM) memory module, enabling multi-document reasoning.



## Key Highlights
- **Dataset:** HotpotQA (distractor)
- **Retrieval:** BM25 paragraph selection
- **Architecture:** BERT + LSTM + NTM Memory
- **Training:** Mixed precision (AMP), AdamW optimizer
- **Evaluation:** Exact Match (EM) and F1 score



## Model Workflow
1. **Paragraph Retrieval:** Uses BM25 to pick top-k relevant paragraphs.  
2. **Tokenization:** BERT tokenizer encodes question + context (max length = 384).  
3. **Memory Reasoning:** The LSTM + NTM memory module refines context understanding.  
4. **Answer Extraction:** A span-based QA head predicts start and end logits.



## Example Results
| Metric | Score |
|--------|-------|
| **Exact Match (EM)** | 62.5% |
| **F1 Score** | 90.5% |



## Run Locally
```bash
pip install torch transformers datasets rank_bm25 tqdm
```

----

**Note:** Originally developed in **April 2025** and pushed in **October 2025**.


