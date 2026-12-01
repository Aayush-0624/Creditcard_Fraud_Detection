# 💳 Credit Card Fraud Detection System

An intelligent Machine Learning-based application that detects fraudulent credit card transactions using data analysis and classification algorithms. The system predicts whether a transaction is **Legitimate** or **Fraudulent** based on transaction features.

## 🚀 Project Overview

Credit card fraud is a major challenge in digital banking and online transactions. This project uses Machine Learning techniques to identify suspicious transactions and help reduce financial losses.

The application takes transaction data as input and uses a trained ML model to predict the possibility of fraud.

## ✨ Features

- Credit card transaction fraud detection
- Machine Learning-based prediction
- Data preprocessing and feature engineering
- Model training and evaluation
- Fraudulent vs. legitimate transaction classification
- Interactive web application using Streamlit
- Prediction results displayed through a user-friendly interface

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine Learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Web application |
| Joblib / Pickle | Model serialization |

## 📂 Project Structure

```text
Credit_Card_Fraud_Detection/
│
├── dataset/
│   └── creditcard.csv
│
├── models/
│   └── fraud_model.pkl
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The dataset is not included in this GitHub repository because of its large file size.*

## 📊 Dataset

The project uses the Credit Card Fraud Detection dataset.

- Dataset source: Kaggle
- Dataset: Credit Card Fraud Detection
- Contains anonymized transaction features.
- Target column: `Class`
  - `0` = Legitimate transaction
  - `1` = Fraudulent transaction

Download the dataset from:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

After downloading, place `creditcard.csv` inside the `dataset/` folder.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Aayush-0624/Creditcard_Fraud_Detection.git
```

### 2. Navigate to the project directory

```bash
cd Creditcard_Fraud_Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the dataset

Download `creditcard.csv` from Kaggle and place it inside the `dataset/` folder.

### 7. Run the application

```bash
streamlit run app.py
```

## 🧠 Machine Learning Workflow

1. Data Collection
2. Data Exploration and Analysis
3. Data Preprocessing
4. Handling Imbalanced Data
5. Model Training
6. Model Evaluation
7. Fraud Prediction

## 📈 Model Evaluation

The model can be evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

For fraud detection, precision and recall are particularly important because the dataset contains significantly fewer fraudulent transactions than legitimate ones.

## 🔮 Future Improvements

- Real-time transaction monitoring
- Advanced anomaly detection
- Improved model performance
- Interactive fraud analytics dashboard
- Deployment using Streamlit Cloud
- Integration with banking transaction systems

## 👨‍💻 Author

**Aayush Sharma**

GitHub: https://github.com/Aayush-0624

---

⭐ If you find this project useful, consider giving it a star!

**Disclaimer:** This project is developed for educational and demonstration purposes. It is not intended to be used as a production banking fraud detection system.
