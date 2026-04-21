# FairXAI-FraudDetection
## Explainable Credit Card Fraud Detection with Fairness Audit Using SHAP

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0-orange.svg)](https://xgboost.ai)
[![SHAP](https://img.shields.io/badge/SHAP-0.50.0-green.svg)](https://shap.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF.svg)](https://www.kaggle.com/datasets/mdsajjadullah/fairxai-fraud-detection-and-fairness-audit)
[![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace-yellow)](https://huggingface.co/datasets/mdsajjadullah/fairxai-shap-eds-fraud-detection)

---

## 📌 Overview

This repository presents a complete, publication-ready pipeline for 
**Explainable Credit Card Fraud Detection** combining state-of-the-art 
machine learning with SHAP-based explainability and a novel 
**Explanation Disparity Score (EDS)** fairness metric.

Most existing fraud detection work focuses solely on predictive accuracy. 
This work goes further by asking:
> *Are the model's explanations equally fair across different customer segments?*

We demonstrate that **prediction fairness and explanation fairness are 
not equivalent** — a finding with direct implications for responsible 
AI deployment in financial systems.

---

## 🔑 Key Contributions

- **Novel Fairness Metric**: Explanation Disparity Score (EDS) — measures 
  whether a model explains its decisions consistently across customer groups
- **Dual-Level Audit**: Both prediction-level and explanation-level fairness 
  are evaluated across 5 spending profiles
- **Strong Baselines**: XGBoost achieves AUC-ROC=0.9802, AUC-PR=0.8743
- **Critical Finding**: High Spenders receive qualitatively different SHAP 
  explanations (V4-driven) vs all other groups (V14-driven), revealing 
  hidden explanation bias invisible to standard accuracy audits

---

## 📊 Results Summary

| Model | AUC-ROC | AUC-PR | F1 | Precision | Recall |
|---|---|---|---|---|---|
| **XGBoost** | **0.9802** | **0.8743** | **0.8195** | **0.7850** | **0.8571** |
| Random Forest | 0.9811 | 0.8064 | 0.5965 | 0.4545 | 0.8673 |
| Logistic Regression | 0.9688 | 0.7256 | 0.1092 | 0.0580 | 0.9184 |

### Fairness Audit — EDS Results

| Metric | EDS Value | Status |
|---|---|---|
| SHAP Magnitude | 0.0345 | ✅ Fair |
| F1 Score | 0.1792 | ⚠️ Disparity Detected |
| Precision | 0.2701 | ⚠️ Disparity Detected |
| Recall | 0.2625 | ⚠️ Disparity Detected |
| AUC-ROC | 0.0266 | ✅ Fair |

### Per-Group Performance

| Spending Profile | F1 | Recall | Fraud Cases |
|---|---|---|---|
| Average Spender | 0.7692 | 0.8333 | 6 / 11,381 |
| High Spender | 0.7778 | 0.8750 | 16 / 11,507 |
| Low Spender | 0.8172 | 0.8837 | 43 / 11,442 |
| Moderate Spender | 0.7500 | 0.6667 | 9 / 11,416 |
| Premium Spender | 0.8936 | 0.8750 | 24 / 11,216 |

> **Finding**: Moderate Spenders are the most under-served group — 
> the model misses 1 in 3 fraud cases for this segment.

---

## 🛠️ Pipeline
Raw Data (284,807 transactions)
↓
EDA + Spending Profile Assignment (5 groups)
↓
Preprocessing (StandardScaler + SMOTE)
↓
Model Training (XGBoost / RF / LR)
↓
SHAP Explanation (Global + Local)
↓
Fairness Audit (EDS across 5 spending profiles)
↓
Publication Figures + CSV Results
---

## 📦 Dataset

**Credit Card Fraud Detection** — ULB Machine Learning Group  
🔗 https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

- 284,807 transactions over 2 days
- 492 fraud cases (0.17% — highly imbalanced)
- 28 PCA-transformed features (V1–V28) + Time + Amount

---

## ⚙️ Installation

```bash
git clone https://github.com/MdSajjadUllah/FairXAI-FraudDetection.git
cd FairXAI-FraudDetection
pip install numpy pandas matplotlib seaborn scikit-learn xgboost shap imbalanced-learn
```




---

## 📐 Explanation Disparity Score (EDS)

The EDS is the novel fairness metric introduced in this work:
EDS = (max_group_value − min_group_value) / mean_across_groups
- **EDS = 0.00** → Perfect fairness across groups  
- **EDS > 0.10** → Significant disparity detected  
- Computed separately for: F1, Recall, Precision, AUC-ROC, SHAP magnitude

---

## 📄 Citation

If you use this work, please cite:

```bibtex
@misc{fairxai_fraud_2025,
  author    = {Sajjad Ullah, Md.},
  title     = {FairXAI-FraudDetection: Explainable Credit Card Fraud 
               Detection with Fairness Audit Using SHAP},
  year      = {2025},
  publisher = {GitHub},
  url       = {https://github.com/MdSajjadUllah/FairXAI-FraudDetection}
}
```

---

## 👤 Author

**Md. Sajjad Ullah**  
🔗 Kaggle: https://www.kaggle.com/datasets/mdsajjadullah/fairxai-fraud-detection-and-fairness-
🔗 GitHub: https://github.com/MdSajjadUllah/FairXAI-FraudDetection
🔗 HuggingFace: https://huggingface.co/datasets/mdsajjadullah/fairxai-shap-eds-fraud-detection
