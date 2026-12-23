# Motor Insurance Claim Prediction Using Machine Learning

## 1. Project Overview

This project focuses on developing a machine learning solution to predict the likelihood of a motor insurance policy resulting in a claim. Using historical motor insurance policyholder and vehicle information, the project explores the relationship between policy characteristics, vehicle specifications, geographical factors and claim occurrence.

The objective is to build and evaluate multiple classification models that can distinguish between policies associated with claim occurrence and those without claims. The project also investigates the factors that contribute most to claim prediction and examines their statistical significance.

The project follows an end-to-end data science workflow, covering data ingestion, exploratory data analysis, data validation, preprocessing, baseline modelling, class imbalance handling, hyperparameter tuning, model evaluation, statistical modelling and model interpretation.

## 2. Business Objective

Motor insurance companies need to assess the risk associated with their insurance policies. Understanding which policy and vehicle characteristics are associated with a higher likelihood of claims can support better-informed underwriting, risk assessment and portfolio management decisions.

The primary business objective is to:

- Assess the likelihood of a motor insurance policy resulting in a claim.
- Identify policyholder, vehicle and geographical characteristics that contribute to claim prediction.
- Compare different machine learning classification algorithms.
- Address class imbalance between claim and non-claim policies.
- Identify important predictors influencing model performance.
- Generate insights that can support insurance risk assessment and decision-making.

**Target Variable: `is_claim`**

| Value | Description |
|---|---|
| 0 | No insurance claim |
| 1 | Insurance claim |

The project predicts claim occurrence from the available policy and vehicle information. It does not establish a specific future prediction horizon, such as the next month or next policy year.

## 3. Dataset Description

The project uses a motor insurance dataset containing policyholder, vehicle and geographical information.

**Dataset dimensions:**
- Total observations: 58,592
- Total columns: 44
- Target variable: `is_claim`
- Claim observations: Approximately 6.4%
- Non-claim observations: Approximately 93.6%

### Key Features

| Feature Category | Examples |
|---|---|
| Policy Information | `policy_tenure` |
| Policyholder Information | `age_of_policyholder` |
| Vehicle Information | `age_of_car`, `make`, `segment`, `model` |
| Engine Specifications | `displacement`, `cylinder`, `max_power`, `max_torque` |
| Vehicle Dimensions | `length`, `width`, `height`, `gross_weight` |
| Safety Features | `airbags`, `is_esc`, `is_tpms`, `is_brake_assist` |
| Geographical Information | `area_cluster`, `population_density` |
| Target | `is_claim` |

The `policy_id` column is treated as an identifier and excluded from model training.

## 4. Project Workflow

The project is organized into ten Jupyter notebooks, each representing a distinct stage of the machine learning workflow.

### N01 – Data Ingestion and Initial Inspection

- Load the motor insurance dataset.
- Examine dataset dimensions and structure.
- Inspect column names and data types.
- Understand the target variable.
- Perform initial data quality checks.

### N02 – Exploratory Data Analysis

- Analyse numerical feature distributions.
- Examine categorical feature distributions.
- Investigate claim and non-claim proportions.
- Calculate claim rates across numerical and categorical features.
- Examine Pearson and Spearman correlations.
- Analyse categorical associations using Cramér's V.
- Identify relationships and patterns among predictors.

### N03 – Data Validation and Business Analysis

- Check missing values.
- Identify duplicate observations and policy IDs.
- Investigate potential outliers using the IQR method.
- Validate non-negative numerical variables.
- Examine identical feature pairs.
- Assess data quality and business-related consistency.

### N04 – Data Preparation and Feature Engineering

- Separate predictors and target variable.
- Exclude the policy identifier.
- Convert numerical-coded categorical variables into categorical data types.
- Perform stratified training-validation splitting.
- Apply One-Hot Encoding to categorical features.
- Apply Standard Scaling to numerical features.
- Use a ColumnTransformer for preprocessing.
- Save processed training and validation datasets.

The preprocessing pipeline is fitted only on the training dataset to avoid data leakage.

### N05 – Baseline Classification Models

Develop four baseline classification models:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting

Evaluate baseline performance using accuracy, precision, recall, F1-score, ROC-AUC and PR-AUC.

### N06 – Class Imbalance Handling

The dataset contains approximately 93.6% non-claim observations and 6.4% claim observations.

To address this imbalance:

- Calculate balanced class weights.
- Apply class weighting to Logistic Regression, Decision Tree and Random Forest.
- Apply sample weighting to Gradient Boosting.
- Compare weighted model performance against baseline models.

The objective is to improve the identification of claim observations without relying on accuracy alone.

### N07 – Hyperparameter Tuning

Apply GridSearchCV with stratified five-fold cross-validation to optimize model hyperparameters.

Models tuned:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

Average Precision (PR-AUC) is used as the primary model selection metric because of the imbalanced target distribution.

### N08 – Model Evaluation and Comparison

Evaluate the tuned models on an independent validation dataset.

The evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrices
- Threshold analysis
- False Positive Rate
- Specificity

Compare different classification thresholds to understand the trade-off between identifying actual claims and generating false positives.

### N09 – Statistical Modeling Using Binomial GLM

Use a Binomial Generalized Linear Model with a Logit link function to examine statistical relationships between predictors and claim occurrence.

The analysis includes:

- Model coefficients
- Standard errors
- P-values
- Confidence intervals
- Odds ratios
- Statistical significance

This provides a statistical perspective alongside the predictive machine learning models.

### N10 – Model Interpretation and Business Insights

Interpret the selected Gradient Boosting model using multiple feature importance techniques:

- Built-in tree-based feature importance.
- Individual permutation importance.
- Grouped permutation importance.

The analysis helps identify the variables that contribute most to the model's predictions and compares their relative importance across different interpretation methods.

## 5. Machine Learning Algorithms

The project evaluates four classification algorithms.

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Establish a statistical classification baseline. |
| Decision Tree | Capture nonlinear relationships through decision rules. |
| Random Forest | Combine multiple decision trees to improve predictive performance. |
| Gradient Boosting | Build an ensemble sequentially to improve prediction performance. |

## 6. Model Evaluation Metrics

Since the dataset is imbalanced, accuracy alone is insufficient to assess model performance.

The following evaluation metrics are used:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall classification correctness. |
| Precision | Measures how many predicted claims are actual claims. |
| Recall | Measures how many actual claims are correctly identified. |
| F1-score | Balances precision and recall. |
| ROC-AUC | Measures the model's ability to distinguish between the two classes across thresholds. |
| PR-AUC | Evaluates precision-recall performance, particularly useful for imbalanced classification. |
| Specificity | Measures how accurately non-claim policies are identified. |
| False Positive Rate | Measures the proportion of non-claim policies incorrectly classified as claims. |

PR-AUC is emphasized during model selection because claim observations represent a relatively small proportion of the dataset.

## 7. Key Findings and Business Insights

The model interpretation analysis identified several important predictors of claim occurrence.

### Important Predictors

The feature importance analysis highlighted:

1. Age of the car
2. Policy tenure
3. Gross weight
4. Cylinder
5. Vehicle height
6. Population density

The relative ranking depends on the feature importance methodology.

Built-in Gradient Boosting importance ranked policy tenure highest, whereas individual and grouped permutation importance ranked age of the car highest.

This difference reflects the fact that the methods measure different aspects of feature importance.

### Business Interpretation

These findings suggest that policy characteristics, vehicle age and vehicle specifications contain useful predictive information for motor insurance claim assessment.

The insights may support:
- Insurance risk assessment.
- Underwriting analysis.
- Portfolio-level claim risk monitoring.
- Further investigation of vehicle and policy characteristics associated with claims.

Feature importance indicates predictive contribution, not causation. The model's predictions should therefore be interpreted as estimates of claim likelihood rather than definitive outcomes.

## 8. Tools and Technologies

| Tool / Library | Application |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data visualization |
| Scikit-learn | Preprocessing, classification and evaluation |
| Statsmodels | Statistical modelling using Binomial GLM |
| Joblib | Saving and loading trained models and processed datasets |
| Jupyter Notebook | Interactive development environment |
| VS Code | Development environment |
| Git and GitHub | Version control and project documentation |

## 9. Repository Structure

```text
Motor-Insurance-Claim-Prediction/
│
├── 01 Data Ingestion and Initial Inspection.ipynb
├── 02 Exploratory Data Analysis.ipynb
├── 03 Data Validation and Business Analysis.ipynb
├── 04 Data Preparation and Feature Engineering.ipynb
├── 05 Baseline Classification Models.ipynb
├── 06 Class Imbalance Handling.ipynb
├── 07 Hyperparameter Tuning.ipynb
├── 08 Model Evaluation and Comparison.ipynb
├── 09 Statistical Modeling Using Binomial GLM.ipynb
├── 10 Model Interpretation and Business Insights.ipynb
│
├── data/
│   └── train.csv
│
├── processed_data/
│   ├── X_train_processed.joblib
│   ├── X_val_processed.joblib
│   ├── y_train.joblib
│   ├── y_val.joblib
│   └── N4_processed_feature_names.csv
│
├── outputs/
│   ├── N05_baseline_model_results.csv
│   ├── N05_confusion_matrices.csv
│   ├── N06_weighted_model_results.csv
│   ├── N06_weighted_confusion_matrices.csv
│   ├── N07_tuned_validation_results.csv
│   ├── N07_cross_validation_results.csv
│   ├── N08_final_model_comparison.csv
│   └── N07_best_*.joblib
│
└── README.md
```

*Note: The structure above describes the main project organization. Only include files and folders that you actually publish in the repository.*

## 10. Limitations

- The target variable represents claim occurrence, but the dataset does not define a specific future prediction period.
- The class distribution is imbalanced, which affects classification performance.
- False positives and false negatives involve different potential business costs.
- Feature importance does not establish causal relationships.
- Statistical significance does not necessarily imply strong predictive importance.
- The validation dataset is used for model comparison and threshold exploration; an additional untouched test dataset would provide stronger evidence of generalization.
- Model performance should be independently validated before any real-world insurance deployment.

## 11. Conclusion

This project demonstrates an end-to-end machine learning workflow for motor insurance claim prediction.

It combines exploratory data analysis, data validation, preprocessing, classification modelling, class imbalance handling, hyperparameter tuning, model evaluation, statistical inference and feature interpretation.

By comparing multiple machine learning algorithms and investigating important predictors, the project provides insights into the characteristics associated with motor insurance claim occurrence.

The overall goal is to develop a data-driven approach that can support insurance claim risk assessment and more informed underwriting and portfolio management decisions.

---

**Project:** Motor Insurance Claim Prediction Using Machine Learning  
**Domain:** Insurance Analytics / Machine Learning  
**Problem Type:** Binary Classification  
**Target Variable:** `is_claim`  
**Primary Model Selection Metric:** PR-AUC  
**Models:** Logistic Regression, Decision Tree, Random Forest and Gradient Boosting
