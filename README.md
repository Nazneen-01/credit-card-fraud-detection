# 💳 Credit Card Fraud Detection Using Machine Learning

## 📌 Project Overview

This project focuses on detecting fraudulent credit card transactions using machine learning techniques. Fraud detection is a highly imbalanced binary classification problem where the goal is to correctly identify fraudulent transactions while minimizing false negatives.

---

## 📊 Dataset

The dataset used is the **Credit Card Fraud Detection Dataset** provided by the Machine Learning Group (ULB) and available on Kaggle.

- Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Total transactions: 284,807
- Fraud cases: 492
- Highly imbalanced dataset

---

## ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

---

## 🤖 Machine Learning Model

- Random Forest Classifier

Random Forest was selected because it:

- Handles imbalanced data relatively well
- Reduces overfitting
- Provides good performance for classification problems

---

## 🔄 Project Workflow

1. Data Loading
2. Data Preprocessing
3. Train-Test Split
4. Model Training
5. Model Evaluation
6. Results Visualization

---

## 📈 Evaluation Metrics

Since fraud detection is an imbalanced classification problem, the following metrics were used:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score

> Recall is especially important in fraud detection because missing a fraudulent transaction is more costly than incorrectly flagging a legitimate one.

---

## ▶️ How to Run the Project

1. Clone the repository:
   git clone https://github.com/Nazneen-01/credit-card-fraud-detection.git

2. Install dependencies:
   pip install -r requirements.txt

3. Download dataset from Kaggle and place it inside:
   data/creditcard.csv

4. Run the project:
   python fraud_detection.py

---

## 📌 Future Improvements

- Hyperparameter tuning
- Use SMOTE for handling imbalance
- Try XGBoost or LightGBM
- Deploy using Flask/Streamlit

---

## 👩‍💻 Author

Nazneen Shaik
