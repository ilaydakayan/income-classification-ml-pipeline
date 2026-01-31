# Income Classification with Logistic Regression & SVM

## Overview
This project predicts whether an individual’s income exceeds $50K per year using structured census-style data.
The focus is on building a clean, interpretable and well-evaluated machine learning pipeline rather than maximising model complexity.

## Problem Statement
Income classification is a binary classification task with a moderately imbalanced target variable.
Model performance is evaluated using precision, recall, F1-score and ROC-AUC, in addition to accuracy.

## Machine Learning Pipeline
The notebook implements an end-to-end workflow including:

- Data cleaning and preprocessing
- Handling missing values using group-wise mode imputation and explicit "Unknown" categories
- Encoding categorical variables (ordinal, binary and one-hot)
- Feature scaling using StandardScaler
- Stratified train-test split
- Baseline modelling with Logistic Regression
- Model comparison using Support Vector Machines (SVM)
- 10-fold cross-validation
- Hyperparameter tuning with GridSearchCV
- Final evaluation using accuracy, precision, recall, F1-score, confusion matrix and ROC-AUC

## Model Performance
Logistic Regression was used as a strong and interpretable baseline model.

The tuned Support Vector Machine (SVM) achieved improved minority-class performance with the following results:

- Accuracy: ~0.82
- ROC-AUC: ~0.86

The performance gain was incremental but meaningful, highlighting the value of model comparison over unnecessary complexity.

## Key Takeaways
- Strong preprocessing enables baseline models to capture most of the signal in structured data.
- Model improvements should be validated using cross-validated metrics rather than single accuracy scores.
- Interpretability and performance should be balanced in real-world applications.

## Tools & Technologies
- Python
- pandas
- NumPy
- scikit-learn
- Logistic Regression
- Support Vector Machines (SVM)
- Cross-validation and GridSearchCV

## Why This Project Matters
This project demonstrates the ability to design a defensible end-to-end machine learning pipeline, apply appropriate evaluation metrics for imbalanced data and make evidence-based modelling decisions.
