# Task 15: End-to-End Machine Learning Pipeline

## 📌 Overview
This project demonstrates a **complete end-to-end machine learning pipeline** using **Scikit-learn Pipelines and ColumnTransformer**.  
It reflects how **real production ML systems** are built by combining preprocessing and model training into a single, reusable pipeline.

The project covers:
- Feature identification
- Automated preprocessing
- Model training and prediction
- Evaluation using multiple metrics
- Saving the entire pipeline for reuse

---

## 🛠 Tools & Technologies
- Python  
- Pandas, NumPy  
- Scikit-learn  
- Jupyter Notebook / Google Colab  

---

## 📊 Dataset
**Primary:** Scikit-learn Breast Cancer Dataset  
**Alternative:** Titanic Dataset  

Target variable:
- Binary classification (`0 / 1`)

---

## 📂 Project Structure
task-15-end-to-end-ml-pipeline/
│
├── notebooks/
│ └── Task15_End_to_End_ML_Pipeline.ipynb
│
├── models/
│ └── ml_pipeline.pkl
│
├── README.md
└── requirements.txt


---

## 🔹 Step 1: Load Dataset & Separate Features

```python
from sklearn.datasets import load_breast_cancer
import pandas as pd

data = load_breast_cancer(as_frame=True)
df = data.frame

X = df.drop("target", axis=1)
y = df["target"]
🔹 Step 2: Identify Feature Types
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

print("Numerical:", list(numerical_features))
print("Categorical:", list(categorical_features))
(Breast Cancer dataset contains only numerical features, but the pipeline supports both.)

🔹 Step 3: Build Preprocessing with ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)
🔹 Step 4: Create Full ML Pipeline
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])
🔹 Step 5: Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
🔹 Step 6: Train Pipeline & Predict
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
🔹 Step 7: Evaluate Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1-score:", f1_score(y_test, y_pred))
🔹 Step 8: Save Complete Pipeline
import joblib

joblib.dump(pipeline, "ml_pipeline.pkl")
Saved file:

ml_pipeline.pkl
(Contains preprocessing + model together)

📈 Sample Results (Typical)
Metric	Score
Accuracy	~97%
Precision	~96%
Recall	~98%
F1-score	~97%
🎯 Final Outcome
After completing this task, the intern:

Understands end-to-end ML workflow

Uses industry-standard pipelines

Avoids data leakage

Builds reusable, production-ready models

Applies correct evaluation metrics
