'''
This program builds a model for churn of credit card customers.
Author: Varun Sivaramakrishnan
Date: June 2026
'''

import os
import joblib
import pandas as pd
# import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from sklearn.metrics import RocCurveDisplay, classification_report

os.environ["QT_QPA_PLATFORM"] = "offscreen"

# import  shap


EDA_DIR = "./images/eda"
RESULTS_DIR = "./images/results"
MODELS_DIR = "./models"
DATA_PATH = "./data/bank_data.csv"


def create_output_directories():
    """
    Create output directories used by the project.

    input:
            None
    output:
            None
    """
    os.makedirs(EDA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def import_data(pth):
    """
    Return a dataframe for the csv found at pth.

    input:
            pth: a path to the csv
    output:
            df: pandas dataframe
    """
    df = pd.read_csv(pth)
    return df


def perform_eda(df):
    """
    Perform EDA on df and save figures.

    input:
            df: pandas dataframe
    output:
            None
    """
    create_output_directories()

    plots = {}

    # Count Plot for df["Churn"]
    fig, ax = plt.subplots()
    sns.countplot(x="Churn", data=df, ax=ax)
    plots["churn_countplot"] = fig

    # Histogram for df["Customer_Age"]
    fig, ax = plt.subplots(figsize=(20, 10))
    sns.histplot(df['Customer_Age'], bins=10, ax=ax)
    plots["customer_age_histplot"] = fig

    fig, ax = plt.subplots(figsize=(20, 10))
    sns.histplot(df['Total_Trans_Ct'], stat='density', kde=True, ax=ax)
    plots["TTC_histplot"] = fig

    # Bar plot for df["Marital_Status"]
    fig, ax = plt.subplots(figsize=(20, 10))
    sns.countplot(
        x='Marital_Status',
        data=df,
        ax=ax
    )
    plots["marital_status_countplot"] = fig

    # Correlation Heatmap
    fig, ax = plt.subplots(figsize=(20, 10))
    corr = df.select_dtypes(include='number').corr()
    sns.heatmap(corr, annot=False, cmap='Dark2_r', linewidths=2, ax=ax)
    plots["correlation_matrix"] = fig

    for name, fig in plots.items():
        fig.savefig(
            f"{EDA_DIR}/{name}.png",
            bbox_inches="tight",
            dpi=300,
        )
        plt.close(fig)


def encoder_helper(df, category_lst, response):
    """
    Encode categorical features.

    input:
            df: pandas dataframe
            category_lst: list of categorical columns
            response: response column name
    output:
            df: updated dataframe
    """

    for category in category_lst:
        category_groups = df.groupby(category)[response].mean()

        df[f"{category}_{response}"] = df[category].map(category_groups)

    return df


def perform_feature_engineering(df, response):
    """
    Split dataset into train and test sets.

    input:
              df: pandas dataframe
              response: response column name
    output:
              X_train, X_test, y_train, y_test
    """

    keep_cols = [
        "Customer_Age",
        "Dependent_count",
        "Months_on_book",
        "Total_Relationship_Count",
        "Months_Inactive_12_mon",
        "Contacts_Count_12_mon",
        "Credit_Limit",
        "Total_Revolving_Bal",
        "Avg_Open_To_Buy",
        "Total_Amt_Chng_Q4_Q1",
        "Total_Trans_Amt",
        "Total_Trans_Ct",
        "Total_Ct_Chng_Q4_Q1",
        "Avg_Utilization_Ratio",
        "Gender_Churn",
        "Education_Level_Churn",
        "Marital_Status_Churn",
        "Income_Category_Churn",
        "Card_Category_Churn"
    ]

    x = df[keep_cols]
    y = df[response]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.3,
        random_state=42
    )

    return x_train, x_test, y_train, y_test


def classification_report_image(
    y_train,
    y_test,
    y_train_preds_lr,
    y_train_preds_rf,
    y_test_preds_lr,
    y_test_preds_rf
):
    """
    Save classification reports as images.

    input:
            predictions and labels
    output:
            None
    """
    create_output_directories()

    reports = {
        "lr_train": classification_report(y_train, y_train_preds_lr),
        "lr_test": classification_report(y_test, y_test_preds_lr),
        "rf_train": classification_report(y_train, y_train_preds_rf),
        "rf_test": classification_report(y_test, y_test_preds_rf),
    }

    for name, report in reports.items():

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.text(
            0.01,
            0.05,
            report,
            fontfamily="monospace",
            fontsize=10,
        )

        ax.axis("off")

        fig.savefig(
            f"{RESULTS_DIR}/{name}_report.png",
            bbox_inches="tight",
            dpi=300,
        )

        plt.close(fig)


def feature_importance_plot(model, x_data, output_pth):
    """
    Save feature importance plot.

    input:
            model, x_data, output path
    output:
            None
    """
    importance_df = pd.DataFrame({"Feature": x_data.columns,
                                  "Importance": model.feature_importances_})

    importance_df = importance_df.sort_values(by="Importance", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 8))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature",
        ax=ax
    )

    ax.set_title("Random Forest Feature Importances")

    fig.savefig(
        f"{RESULTS_DIR}/feature_importances.png",
        bbox_inches="tight"
    )
    plt.close(fig)

# def train_models(x_train, x_test, y_train, y_test):


def train_models(x_train, y_train, x_test, y_test):
    """
    Train models and save outputs.

    input:
            train/test data
    output:
            None
    """
    create_output_directories()

    rfc = RandomForestClassifier(random_state=42)
    lrc = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=3000))
    ])

    param_dist = {
        'n_estimators': [200, 300],
        'max_features': ['sqrt'],
        'max_depth': [5, 8, 10],
        'min_samples_split': [5, 10],
        'min_samples_leaf': [2, 4],
        'criterion': ['gini']
    }

    cv_rfc = RandomizedSearchCV(
        estimator=rfc,
        param_distributions=param_dist,
        n_iter=12,
        cv=3,
        random_state=42,
        n_jobs=1,
        error_score='raise'
    )

    cv_rfc.fit(x_train, y_train)
    lrc.fit(x_train, y_train)

    joblib.dump(cv_rfc.best_estimator_, os.path.join(MODELS_DIR, "rfc_model.pkl"))
    joblib.dump(lrc, os.path.join(MODELS_DIR, "logistic_model.pkl"))

    plt.figure(figsize=(15, 8))
    ax = plt.gca()

    RocCurveDisplay.from_estimator(
    cv_rfc.best_estimator_,
    x_test,
    y_test,
    ax=ax,
    alpha=0.8
)

    RocCurveDisplay.from_estimator(
    lrc,
    x_test,
    y_test,
    ax=ax,
    alpha=0.8
)

    plt.savefig(f"{RESULTS_DIR}/roc_curve.png")
    plt.close()

    y_train_preds_rf = cv_rfc.best_estimator_.predict(x_train)
    y_test_preds_rf = cv_rfc.best_estimator_.predict(x_test)

    y_train_preds_lr = lrc.predict(x_train)
    y_test_preds_lr = lrc.predict(x_test)

    classification_report_image(y_train, y_test, y_train_preds_lr, y_train_preds_rf, y_test_preds_lr, y_test_preds_rf)

    feature_importance_plot(cv_rfc.best_estimator_, x_train, RESULTS_DIR)

if __name__ == "__main__":
    create_output_directories()

    df = import_data(DATA_PATH)

    # Binary Churn column
    df['Churn'] = df['Attrition_Flag'].apply(
        lambda val: 0 if val == "Existing Customer" else 1)

    perform_eda(df)

    category_columns = [
        "Gender",
        "Education_Level",
        "Marital_Status",
        "Income_Category",
        "Card_Category",
    ]

    df = encoder_helper(df, category_columns, "Churn")
    x_train, x_test, y_train, y_test = perform_feature_engineering(df, "Churn")
    train_models(x_train, y_train, x_test, y_test)
