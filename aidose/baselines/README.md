# Baselines

## 1. Overview

This folder contains the code used to train and evaluate the models reported in the paper *Risk Stratification of Dosing Errors in Clinical Trials Using Machine Learning*. The following models are included:

- **Logistic regression**: a linear baseline trained on the structured features.
- **XGBoost**: a gradient-boosted tree model trained on the structured features (categorical, binary, and numeric).
- **ClinicalModernBERT**: a BERT-style model trained on the text features only.
- **LateFusion**: a multimodal model that combines the predicted probabilities of XGBoost and ClinicalModernBERT.


---

## 2. Repository Structure

### Entry points
* **`main.py`**: trains and evaluates all models.
* **`sensitivity_analysis.py`**: retrains XGBoost for alternative labeling thresholds p₀ (Figure S1).
* **`feature_importance_analysis.py`**: SHAP values for XGBoost and field-level occlusion for ClinicalModernBERT (Figure 8).

### Models
* **`our_logistic.py`**: logistic regression on structured features.
* **`our_xgboost.py`**: XGBoost on structured features.
* **`our_clinicalModernBERT.py`**: ClinicalModernBERT on text features.
* **`LateFusionMultimodal.py`**: LateFusion, combining XGBoost and ClinicalModernBERT probabilities.

### Training components
* **`CustomTrainer.py`**: Hugging Face `Trainer` with class-balanced batches (`CustomTrainer`, `BalancedBatchSampler`).
* **`DosingErrorDataset.py`**: dataset wrapper for ClinicalModernBERT.
* **`construct_hyperparameter_search.py`**: Optuna search spaces for XGBoost and LateFusion.

### Utilities
* **`preprocessing.py`**: dataset preparation for each model.
* **`constants.py`**: paths and fixed names.
* **`utils.py`**: metrics and helper functions.