# Predict Customer Churn

- Project **Predict Customer Churn** of ML DevOps Engineer Nanodegree (Udacity)

---

## Project Description
This model predicts which customers will churn. The Machine Learning pipeline reads the data, performs exploratory data analyses, encodes categorical variables, performs feature engineering to derive the training and testing sets, and finally constructs the machine learning model. Random Forests and Logistic Regression models are used in the predictive modeling.
---

## Files and Data Description

### Main Files

- `churn_library.py`  
  This script comprises functions that are used to build the machine learning pipeline. It creates exploratory data analyses, develops features, and trains the model.
- `churn_script_logging_and_tests.py`  
  This script contains a test function to test the functions in churn_library.py. It runs the tests and logs the output.
- `churn_notebook.ipynb`  
  This notebook contains the machine learning pipeline that was provided. It doesn't use a modular approach but it builds the machine learning pipeline and trains the model.
---

### Data

- `data/bank_data.csv`  
The dataset comprises 22 features and 10,127 records. "Churn" is the target variable and is derived from "Attrition_Flag".
---

### Output Directories

After running the project, outputs will be saved to:

- EDA images → `images/eda/`
- Model results → `images/results/`
- Models → `models/`
- Logs → `logs/churn_library.log`

---

## Running the Files

### 1. Run the Pipeline

```bash
python churn_library.py
```

This script creates the features and trains the model. The output files are stored in their respective directories.
---

### 2. Run Tests and Logging

```bash
python churn_script_logging_and_tests.py
```

This script runs the test for each helper function in churn_library.py. The log file contains the log produced by the code and is stored in the log folder.
---

## Expected Outputs


Minimum expected outputs:

- Models:
  - `models/rfc_model.pkl`
  - `models/logistic_model.pkl`

- Images:
  - EDA plots in `images/eda/`
  - Model evaluation plots in `images/results/`

- Logs:
  - `logs/churn_library.log`

---

## Notes

A grid search is used for the random forest model, and a logistic regression model is trained as well.
