# My Churn Prediction Project

**Short**: A Python project that predicts telecom customer churn using machine learning (SVM, Neural Network, Naive Bayes, Decision Tree).  
This project pre-processes the IBM Telco Customer Churn dataset, trains models and reports accuracy, precision, recall and F1 score.

---

## Project structure


---

## About the dataset

This project expects the IBM Telco Customer Churn dataset (from Kaggle) or a cleaned variant named `churn_cleaned_new.csv`. The script will:

- Detect the `Churn` column (case-insensitive) or use the last column as the label.
- Convert label to 0/1 (No/Yes).
- Drop common ID columns such as `customerID` if present.
- One-hot encode categorical features.
- Scale numeric features (StandardScaler).
- Reduce dimensionality using PCA (default 15 components, clipped to available features).

> Put the CSV in `dataset/churn_cleaned_new.csv`.

---

## How to run

1. Clone this repo (or copy files) into a folder.
2. Put your dataset file at `dataset/churn_cleaned_new.csv`.
3. Create & activate a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

## License & Credits

**License:** This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

**Credits:**  
- Dataset: [IBM Telco Customer Churn Dataset](https://www.kaggle.com/blastchar/telco-customer-churn)  
- Libraries used: `scikit-learn`, `numpy`, `pandas`  
- Author: Krish

