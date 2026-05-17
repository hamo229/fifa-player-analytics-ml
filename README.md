# FIFA Player Performance Analysis — Machine Learning System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

&gt; A comprehensive end-to-end Machine Learning pipeline that analyzes FIFA player statistics to **predict market value** (regression) and **classify performance tiers** (classification) using classical ML algorithms and ensemble methods.

---

## 🏆 Project Overview

This project implements a unified scouting analytics system built on the FIFA player dataset (~19,667 players). It covers the full ML lifecycle from exploratory data analysis to production-ready ensemble models, comparing baseline linear models against advanced tree-based, kernel-based, and instance-based learners.

### Key Objectives
- **Regression:** Predict `Value Per M$` (market value in millions) from player attributes
- **Classification:** Assign players to performance tiers (`Low`, `Mid`, `High`, `Elite`) based on Overall Rating
- **Ensemble Learning:** Stack multiple model families to outperform individual baselines
- **Cross-Validation:** Validate model stability across stratified K-Folds

---

## 📊 Dataset

| Feature | Description |
|---------|-------------|
| `Name` | Player name |
| `Country` | Nationality |
| `Position` | Playing position (GK, CB, LW, ST, etc.) |
| `Age` | Player age |
| `Overall_Rating` | Current overall ability score |
| `Future Potential` | Potential ability score |
| `Team` | Club team |
| `Value Per M$` | **Target (Regression)** — Market value in millions |
| `Total_Stats Score` | Aggregated statistics score |

- **Shape:** 19,667 rows × 9 columns
- **Missing Values:** None
- **Target Distribution:** Heavily right-skewed (log1p transformation applied)

---




## ⚙️ Tech Stack

| Layer | Tools |
|-------|-------|
| **Data** | `numpy`, `pandas` |
| **Visualization** | `matplotlib`, `seaborn` |
| **ML** | `scikit-learn` |
| **Preprocessing** | `ColumnTransformer`, `Pipeline`, `OneHotEncoder`, `StandardScaler`, `PolynomialFeatures` |
| **Regression** | `LinearRegression`, `Ridge`, `Lasso`, `RandomForestRegressor`, `SVR`, `KNeighborsRegressor`, `StackingRegressor` |
| **Classification** | `LogisticRegression`, `GaussianNB`, `BernoulliNB`, `ComplementNB`, `RandomForestClassifier`, `SVC`, `KNeighborsClassifier`, `StackingClassifier` |
| **Validation** | `KFold`, `StratifiedKFold`, `GridSearchCV`, `learning_curve` |

---

## 🔬 Methodology

### 1. Exploratory Data Analysis (EDA)
- Distribution analysis & skewness correction (log1p)
- Correlation matrix heatmap
- Position-based rating analysis
- Outlier detection via IQR method

### 2. Data Preprocessing
- **Categorical encoding:** One-Hot Encoding (`Position`, `Country`, `Team`)
- **Numerical scaling:** StandardScaler
- **Target transformation:** `log1p(Value Per M$)` for normality
- **Tier creation:** Quartile-based classification (`Low` < p25 ≤ `Mid` < p50 ≤ `High` < p75 ≤ `Elite`)

### 3. Regression Pipeline
| Model | Test R² | Test RMSE |
|-------|---------|-----------|
| Baseline Linear Regression | 0.8701 | 2.4388 |
| Polynomial Ridge (deg 2) | 0.9483 | 2.4388 |
| **Random Forest Regressor** | **0.9747** | **1.5464** |
| SVR (RBF) | 0.9748 | 2.5572 |
| **Stacking Ensemble** | **0.9790** | 2.2226 |

### 4. Classification Pipeline
| Model | Test Accuracy | Macro F1 |
|-------|--------------|----------|
| Baseline Logistic Regression | 0.8002 | 0.7954 |
| GaussianNB | 0.6950 | — |
| BernoulliNB | 0.6573 | — |
| Random Forest Classifier | 0.8297 | 0.8253 |
| **SVC (RBF)** | **0.8551** | **0.8515** |
| KNN (k=10, distance) | 0.7483 | 0.7432 |
| **Stacking Ensemble** | **0.8536** | **0.8496** |

### 5. Cross-Validation Stability
- **Regression:** 5-Fold CV RMSE = `1.3162 ± 0.3446` (Random Forest)
- **Classification:** 5-Fold Stratified CV Accuracy = `0.8552 ± 0.0047` (SVC)

---

## 🚀 Quick Start

### Installation
```bash
git clone https://github.com/yourusername/fifa-player-analytics-ml.git
cd fifa-player-analytics-ml
pip install -r requirements.txt
