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

## 🗂️ Project Structure
