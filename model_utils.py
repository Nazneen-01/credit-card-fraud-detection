# This file contains reusable ML functions.
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)


def load_data(path):
    df = pd.read_csv(path)
    return df


def preprocess_data(df):
    scaler = StandardScaler()
    df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
    df['Time_scaled'] = scaler.fit_transform(df[['Time']])
    df.drop(['Amount', 'Time'], axis=1, inplace=True)

    X = df.drop('Class', axis=1)
    y = df['Class']
    return X, y


def split_data(X, y):
    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC AUC": roc_auc_score(y_test, y_prob),
        "Confusion Matrix": confusion_matrix(y_test, y_pred)
    }

    return metrics


def plot_all_results(df, model, X, cm):
    plt.figure(figsize=(18, 5))

    # 1️⃣ Class Distribution
    plt.subplot(1, 3, 1)
    df['Class'].value_counts().plot(kind='bar')
    plt.title("Class Distribution")
    plt.xlabel("Class (0 = Legit, 1 = Fraud)")
    plt.ylabel("Count")

    # 2️⃣ Confusion Matrix
    plt.subplot(1, 3, 2)
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    # 3️⃣ Feature Importance
    plt.subplot(1, 3, 3)
    plt.bar(range(len(model.feature_importances_)), model.feature_importances_)
    plt.title("Feature Importance")
    plt.xlabel("Feature Index")
    plt.ylabel("Importance")

    plt.tight_layout()
    plt.show()
