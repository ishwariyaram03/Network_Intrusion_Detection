# Network Intrusion Detection – Cyber Attack Classification & Interactive Dashboard

## Project Overview

Network Intrusion Detection is an end-to-end Machine Learning and Cybersecurity Data Science project built using the CICIDS2017 dataset.

The project focuses on analyzing network traffic features, identifying anomalous packet behaviors, handling severe class imbalance, and classifying multiple types of cyber attacks accurately.

It uses Python, Scikit-learn, Imbalanced-learn, XGBoost, and Streamlit to transform raw network flow logs into a predictive intrusion detection pipeline and an interactive dashboard.

## Objectives

- Analyze network traffic patterns and flow-level features across benign and malicious connections.
- Preprocess high-dimensional network data by handling missing values, duplicate rows, and extreme outliers.
- Address severe class imbalance among rare attack categories (such as Bots and Web Attacks).
- Train, tune, and compare multiple multiclass classification algorithms.
- Evaluate model performance using precision, recall, F1-score, and confusion matrices.
- Build an interactive dashboard to visualize traffic insights and classify network intrusions.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Data analysis, modeling, and processing |
| Pandas | Data manipulation and cleaning |
| NumPy | Numerical operations and memory optimization |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Preprocessing pipelines, model training, and evaluation |
| Imbalanced-learn | Handling class imbalance with SMOTE inside CV pipelines |
| XGBoost | Gradient boosted multiclass classification |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Exploratory data analysis and model experimentation |
| VS Code | Development environment |

## Project Workflow

1. Data Collection
2. Memory Optimization (Downcasting `float64`/`int64` to `float32`/`int32`)
3. Data Cleaning and Preprocessing (Whitespace stripping, duplicate removal, imputation)
4. Exploratory Data Analysis (EDA)
5. Univariate Analysis
6. Bivariate and Multivariate Analysis
7. Correlation and Outlier Analysis
8. Train-Test Split (Stratified) & Leakage-Safe Pipeline Setup
9. Class Imbalance Handling (`SMOTE` on training folds only)
10. Model Training & Hyperparameter Tuning (`GridSearchCV`)
11. Model Evaluation (`classification_report`, `confusion_matrix`)
12. Interactive Streamlit Dashboard & Insights

## Dataset

The project uses the CICIDS2017 Network Intrusion Evaluation Dataset.

The dataset contains 52 numeric network flow features across multiple traffic classes:

- Benign (Normal Traffic)
- DDoS
- DoS
- Port Scanning
- Brute Force
- Web Attacks
- Bots

## Key Analysis Areas

### 1. Data Quality & Optimization
- Memory reduction via numeric downcasting (`float64`/`int64` to `float32`/`int32`)
- Stripping whitespace from column headers and `Attack Type` labels
- Removing duplicate traffic records
- Checking anomalous/sentinel values (e.g., negative `min_seg_size_forward`)

### 2. Exploratory Data Analysis (EDA)
- Class distribution and imbalance assessment
- Feature distributions and skewness across attack types
- Correlation analysis among network flow features

### 3. Preprocessing & Imbalance Handling
- Median imputation via `SimpleImputer` (fit strictly after train-test split)
- Outlier-resilient scaling via `RobustScaler`
- Target encoding with `LabelEncoder`
- Oversampling minority attack classes using `SMOTE` within `imblearn.pipeline.Pipeline`

### 4. Machine Learning Modeling
- Logistic Regression (`LogisticRegression`)
- Decision Tree Classifier (`DecisionTreeClassifier`)
- Random Forest Classifier (`RandomForestClassifier`)
- K-Nearest Neighbors (`KNeighborsClassifier`)
- XGBoost Classifier (`XGBClassifier`)

### 5. Model Evaluation
- Hyperparameter optimization with `GridSearchCV`
- Per-class Precision, Recall, and Macro/Weighted F1-score (`classification_report`)
- Multiclass error breakdown (`confusion_matrix`)

## Machine Learning Concepts Covered

- Stratified Train-Test Splitting
- `ColumnTransformer` & `Pipeline` (Preventing Data Leakage)
- `RobustScaler` & `SimpleImputer`
- `OneHotEncoder` & `LabelEncoder`
- Synthetic Minority Over-sampling Technique (`SMOTE`)
- Hyperparameter Tuning (`GridSearchCV`)
- Multiclass Classification Evaluation

## Dashboard

The Streamlit dashboard provides interactive visualizations, traffic analysis, and model evaluation metrics.

Dashboard sections:

- Project Overview
- Network Traffic & Attack Distribution
- Exploratory Data Analysis (EDA)
- Model Performance & Comparison
- Confusion Matrix & Classification Metrics
- Cyber Attack Prediction

## Project Structure

```text
Network-Intrusion-Detection/
│
├── dataset/
│
├── notebooks/
│   └── EDA.ipynb
│
├── streamlit/
│   └── app.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

*Update the folder structure above to match your actual project files.*

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Network-Intrusion-Detection.git
```

### 2. Navigate to the project folder

```bash
cd Network-Intrusion-Detection
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit dashboard

```bash
streamlit run streamlit/app.py
```

## Key Outcomes

This project demonstrates how end-to-end machine learning pipelines, leakage-safe preprocessing, and imbalance handling can be applied to high-volume network traffic data to detect and classify cyber attacks effectively.

## Ishwariya Ramanathan

**Network Intrusion Detection – Cyber Attack Classification Project**

Developed as part of the HCL GUVI Data Science Program.
