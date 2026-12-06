# Income Level Prediction: A Machine Learning Approach Using the UCI Adult Dataset

This project predicts whether an individual's income exceeds $50K/year using demographic and employment features from the UCI Adult Census Income dataset. It's a binary classification task that walks through the full ML pipeline — data cleaning, encoding, model training, and evaluation.

## Dataset

- Source: [UCI Adult Census Income dataset](https://archive.ics.uci.edu/dataset/2/adult)
- 48,842 rows, 15 columns (6 numerical, 9 categorical)
- Target: income `<=50K` or `>50K` (imbalanced, ~76%/24%)

## Preprocessing

- Dropped rows with missing values (marked as `"?"`) and duplicate rows
- Encoded categorical features (label/one-hot encoding depending on the variable)
- Dropped the `final weight` column (not predictive)
- Final shape after cleaning: 45,175 rows × 14 columns

## Models

Three models were trained on an 80:20 train/test split:

| Model | Accuracy | F1 Score |
|---|---|---|
| **Neural Network** | **0.846** | **0.665** |
| KNN | 0.834 | 0.647 |
| Logistic Regression | 0.820 | 0.554 |

The Neural Network performed best overall (AUC: 0.91), likely due to its ability to capture nonlinear relationships in the data.

## Repository Structure

```
income-prediction/
├── data/
│   └── adult.csv          # UCI Adult dataset
├── notebook.ipynb          # Full analysis: preprocessing, training, evaluation
├── lab_report.docx              # Written report
└── README.md
```

## How to Run

1. Clone the repo:
   ```bash
   git clone https://github.com/khadizaSara/income-prediction.git
   cd income-prediction
   ```
2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```
3. Open `notebook.ipynb` in Jupyter or Google Colab and run all cells.

## Future Improvements

- Hyperparameter tuning
- Handling class imbalance (e.g., SMOTE)
- Trying ensemble models like Random Forest or XGBoost

## Author

**Khadizatul Kubra**
Department of Computer Science and Engineering, BRAC University
