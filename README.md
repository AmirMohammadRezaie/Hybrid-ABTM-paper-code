# Hybrid-ABTM-paper-code

Implementation of the **A Hybrid Attention-Based Transformer Model for Arabic News Classification Using Text Embedding and Deep Learning** for Arabic text classification.  
This repository reproduces the pipeline from the reference paper, including preprocessing, feature extraction, model building, evaluation, and interpretability with **LIME**.

---

## Project Overview

- **Task:** Classify Arabic texts into 5 categories → Sport, Politics, Culture, Economy, Diverse.
- **Pipeline:**
  1. **Feature Extraction:** TF-IDF (1000 features) + BoW (1000 features).
  2. **Custom Attention Embedder:** Token + Positional embeddings → Multi-head attention.
  3. **Hybrid Sequence Layers:** BiGRU (256) → BiLSTM (128) → Transformer Block (256).
  4. **Fusion Layer:** Global Average Pooling + TF-IDF + BoW.
  5. \*\*Dense → Dropout (0.1) → Softmax (5 classes).

---

## Model Configuration (CONFIG)

| Parameter          | Value |
| ------------------ | ----- |
| MAX_LEN            | 512   |
| EMBED_DIM          | 256   |
| NUM_HEADS          | 2     |
| GRU_UNITS          | 256   |
| LSTM_UNITS         | 128   |
| FF_DIM             | 256   |
| DENSE_UNITS        | 64    |
| DROPOUT            | 0.1   |
| TFIDF_MAX_FEATURES | 1000  |
| BOW_MAX_FEATURES   | 1000  |
| NUM_CLASSES        | 5     |

---

## Results (TEST set)

| Metric      | Value      |
| ----------- | ---------- |
| Accuracy    | **0.9454** |
| F1-macro    | 0.9306     |
| F1-micro    | 0.9454     |
| F1-weighted | 0.9452     |

---

## Per-class Metrics

| Label    | Precision | Recall | F1     | Support |
| -------- | --------- | ------ | ------ | ------- |
| Sport    | 0.9309    | 0.9563 | 0.9435 | 2748    |
| Politics | 0.9597    | 0.9603 | 0.9600 | 3346    |
| Culture  | 0.8932    | 0.8390 | 0.8653 | 2832    |
| Economy  | 0.8837    | 0.9053 | 0.8944 | 4096    |
| Diverse  | 0.9900    | 0.9895 | 0.9898 | 8736    |

---

## Training Curves

- **Accuracy Curve:**  
  ![Accuracy](figures/accuracy-curve.png)

- **Loss Curve:**  
  ![Loss](figures/loss-curve.png)

- **Training and Val Accuracy:**  
  ![Accuracy](figures/training-and-val-accuracy.png)

- **Training and Val Loss:**  
  ![Loss](figures/training-and-val-loss.png)

---

## Evaluation Plots

- **Confusion Matrix (normalized):**  
  ![Confusion Matrix](<figures/Normalized-Confusion-Matrix-(TEST).png>)

- **ROC Curves (per-class, micro, macro):**  
  ![ROC Curves](figures/roc.png)

- **Precision–Recall Curves (per-class):**  
  ![PR Curves](figures/precision_recall_curves.png)

---

## Interpretability (LIME)

LIME explanations highlight the most influential Arabic words contributing to the model’s decision.  
This helps understand **why** the model predicts a certain category.

- **Economy example (true=Economy, pred=Economy):**  
  ![LIME Economy](figures/economy-lime.png)

  ![LIME Economy](figures/economy.png)

- **Diverse example (true=Diverse, pred=Diverse):**  
  ![LIME Diverse](figures/diverse-lime.png)

  ![LIME Diverse](figures/diverse.png)

---

##  Reference

This repository contains an implementation of the following paper:

> **A Hybrid Attention-Based Transformer Model for Arabic News Classification Using Text Embedding and Deep Learning**  
> MD. Mithun Hossain, MD. Shakil Hossain, Mejdl Safran, Sultan Alfarhood, Meshal Alfarhood, and M. F. Mridha (Senior Member, IEEE)  
> [DOI: 10.1109/ACCESS.2024.3522061](https://doi.org/10.1109/ACCESS.2024.3522061)  
> [IEEE Xplore Link](https://ieeexplore.ieee.org/document/10813345)

This repo reproduces the architecture, preprocessing pipeline, augmentation strategy (with Arabic WordNet), hybrid feature fusion (TF-IDF + BoW + Transformer embeddings), and evaluation experiments described in the paper.  
Additionally, visualizations such as confusion matrix, ROC curves, precision-recall curves, training dynamics, and LIME interpretability are included.


## Repository Structure
