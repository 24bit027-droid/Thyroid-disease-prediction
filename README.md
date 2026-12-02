# Thyroid Disease Prediction

A machine learning lab project that predicts whether a patient has a thyroid condition
(hyperthyroid or hypothyroid) using medical history and blood-test values (TSH, T3, TT4, T4U, FTI, etc.).

## Dataset
 the UCI/OpenML "Sick" thyroid dataset automatically.

## Approach
1. Load and explore the data
2. Build a yes/no target (thyroid disease or not)
3. Clean it (drop ID and almost-empty columns, fix impossible ages, fill missing values)
4. Preprocess with a scikit-learn pipeline (scaling + one-hot encoding)
5. Train Logistic Regression and Random Forest with class weighting
6. Evaluate using F1, recall and ROC-AUC (accuracy alone is misleading on imbalanced data)
7. Save the best model

## How to run
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
pip install ipykernel
```
Then open `thyroid_disease_prediction.ipynb` in VS Code, select the `venv` kernel and run all cells.

## Files
| File | What it is |
|Thyroid prediction|detects presence of thyroid|
| `thyroid_disease_prediction.ipynb` | Main notebook |
| `data/thyroidDF.csv` | Kaggle dataset (you add this,IF NEEDED) |
| `requirements.txt` | Python libraries needed |
| `thyroid_model.joblib` | Saved trained model (created after running) |
| `confusion_matrices.png`, `feature_importance.png` | Result plots |

## Results
                     F1      ROC AUC
logistic regression 0.500	0.965
Random Forest	 .946	0.999

## Disclaimer
 Not for real medical diagnosis.

## Author
Harsh indulkar,ietdavv,24I5027
