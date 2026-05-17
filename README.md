# FIFA Player Performance Analysis — Machine Learning Project

> A machine learning project that analyzes FIFA player statistics to predict player market value and classify player performance levels using different ML models.

---

## Project Overview

This project was built using the FIFA players dataset (~19,667 players).  
The goal was to apply different machine learning techniques for both regression and classification tasks while comparing multiple algorithms and evaluating their performance.

### Main Objectives
- Predict player market value (`Value Per M$`)
- Classify players into performance tiers (`Low`, `Mid`, `High`, `Elite`)
- Compare traditional ML models with ensemble methods
- Evaluate model performance using Cross Validation

---

## Dataset

The dataset contains information about FIFA players including:

| Feature | Description |
|---------|-------------|
| Name | Player name |
| Country | Nationality |
| Position | Playing position |
| Age | Player age |
| Overall_Rating | Overall player rating |
| Future Potential | Potential rating |
| Team | Club team |
| Value Per M$ | Market value in millions |
| Total_Stats Score | Total player statistics score |

### Dataset Information
- Rows: 19,667
- Columns: 9
- Missing Values: None

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## Machine Learning Models

### Regression Models
- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- Support Vector Regressor (SVR)
- KNN Regressor
- Stacking Regressor

### Classification Models
- Logistic Regression
- Gaussian Naive Bayes
- Bernoulli Naive Bayes
- Random Forest Classifier
- Support Vector Classifier (SVC)
- KNN Classifier
- Stacking Classifier

---

## Data Preprocessing

The preprocessing steps included:
- One-Hot Encoding for categorical features
- Feature scaling using StandardScaler
- Log transformation for skewed target values
- Splitting data into training and testing sets

---

## Model Evaluation

### Regression Results

| Model | R² Score |
|------|----------|
| Linear Regression | 0.8701 |
| Polynomial Ridge | 0.9483 |
| Random Forest Regressor | 0.9747 |
| SVR | 0.9748 |
| Stacking Regressor | 0.9790 |

### Classification Results

| Model | Accuracy |
|------|-----------|
| Logistic Regression | 0.8002 |
| Random Forest Classifier | 0.8297 |
| SVC | 0.8551 |
| Stacking Classifier | 0.8536 |

---

## Project Steps

1. Data Cleaning and Exploration
2. Exploratory Data Analysis (EDA)
3. Feature Engineering
4. Data Preprocessing
5. Model Training
6. Hyperparameter Tuning
7. Model Evaluation
8. Cross Validation

---

## Key Insights

- Overall Rating was one of the strongest features affecting player market value.
- Ensemble models achieved better performance than baseline models.
- Applying log transformation improved regression performance.
- SVC achieved the best classification accuracy.

---


## How to Run

```bash
git clone https://github.com/hamo229/fifa-player-analytics-ml.git

cd fifa-player-analytics-ml

pip install -r requirements.txt
