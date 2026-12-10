# forest-fires-regression-project
Forest Fires Regression & Classification Lab


Project Overview

This notebook analyzes the Forest Fires dataset (forestfires.csv) to predict burned area severity using regression models and fire occurrence (area > 0) using binary classification models.

Workflow & Methodology

1. Data Cleaning & EDA: Checked data types and null values, removed 4 duplicate rows, inspected outliers and feature correlations, and applied a log1p transformation to reduce target skewness from 12.80 to 1.22.
2. Baseline & Polynomial Regression: Built an 8-feature linear baseline and expanded it with quadratic (temp_sq) and interaction (temp_x_RH) terms using a reproducible 80/20 split (random_state=80).
3. Model Diagnostics: Evaluated residuals, inspected model coefficients, identified top test-set prediction errors, and checked influential observations using Cook's Distance.
4. Full Feature Pipelines & Regularization: Built leak-free preprocessing pipelines (StandardScaler + OneHotEncoder) to compare Linear Regression, Ridge (alpha=10.0), Lasso (alpha=0.05), and Random Forest Regressor using 5-fold cross-validation.
5. Binary Classification: Reframed the target (area > 0) using a stratified 80/20 split (random_state=80) to compare Logistic Regression and Random Forest Classifier on accuracy and F1-score.

Key Results

• Best Regression Model: Lasso (alpha=0.05) achieved the lowest 5-fold CV RMSE (1.4316) and a test RMSE of 1.4814 on log_area (21.95 ha Test MAE), effectively zeroing out noisy calendar features while retaining key weather drivers (wind, DMC, RH).
• Best Classification Model: Logistic Regression achieved 56.31% accuracy and an F1-score of 0.6218 (compared to 55.34% accuracy and 0.6102 F1-score for Random Forest).

Files

• forestfires.csv — Dataset used for analysis
• Summative_Lab_Regression.ipynb — Complete Jupyter Notebook with code, visualizations, and commentary
