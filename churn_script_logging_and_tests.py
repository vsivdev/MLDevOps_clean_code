'''
Code to test churn_library.py
Author: Varun Sivaramakrishnan
Date: June 2026
'''
import logging
import os
from pathlib import Path

import churn_library as cls

LOGS_DIR = "./logs"
LOG_FILE = os.path.join(LOGS_DIR, "churn_library.log")
DATA_PATH = "./data/bank_data.csv"

EDA_DIR = "./images/eda"
RESULTS_DIR = "./images/results"
MODELS_DIR = "./models"

Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)

logger = logging.getLogger()
logger.setLevel(logging.INFO)

file_handler = logging.FileHandler(LOG_FILE, mode="w")

formatter = logging.Formatter(
    "%(name)s - %(levelname)s - %(message)s"
)

file_handler.setFormatter(formatter)

logger.addHandler(file_handler)


def test_import():
    """Test data import."""
    try:
        df = cls.import_data(DATA_PATH)

        logging.info("SUCCESS: The file was found" )
    except FileNotFoundError as err:

        logging.error("The file wasn't found")
        raise err

    try:
        assert df.shape[0] > 0
        assert df.shape[1] > 0

    except AssertionError as err:

        logging.error("There is no dataframe")
        raise err


def test_eda():
    """Test EDA."""
    try:
        df = cls.import_data(DATA_PATH)
        
        df["Churn"] = df["Attrition_Flag"].apply(
            lambda val: 0 if val == "Existing Customer" else 1
        )

        cls.perform_eda(df)

        files = ["churn_countplot.png","customer_age_histplot.png","TTC_histplot.png","marital_status_countplot.png","correlation_matrix.png"]
        # TODO:
        for file in files:
            assert os.path.exists(os.path.join(EDA_DIR, file))

            
        logging.info("SUCCESS: The output files exist")

    except Exception as err:

        logging.error("The output file(s) don't exist")
        raise err


def test_encoder_helper():
    """Test encoding."""
    try:
        df = cls.import_data(DATA_PATH)

        df["Churn"] = df["Attrition_Flag"].apply(
            lambda val: 0 if val == "Existing Customer" else 1
        )

        response = "Churn"
       
        category_columns = [
        "Gender",
        "Education_Level",
        "Marital_Status",
        "Income_Category",
        "Card_Category",
    ]
        encoded_df = cls.encoder_helper(df, category_columns, response)
        
        # assert encoded columns exist
        for category in category_columns:
            assert f"{category}_{response}" in encoded_df.columns
       
        logging.info("SUCCESS: The encoded columns exist")
    except Exception as err:

        logging.error("The encoded columns don't exist")
        raise err


def test_perform_feature_engineering():
    """Test feature engineering."""
    try:
        df = cls.import_data(DATA_PATH)

        df["Churn"] = df["Attrition_Flag"].apply(
            lambda val: 0 if val == "Existing Customer" else 1
        )

        category_columns = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
    ]

        df = cls.encoder_helper(
        df,
        category_columns,
        "Churn"
    )
        # call function
        x_train, x_test, y_train, y_test = cls.perform_feature_engineering(df, "Churn")
        # assert outputs
        assert x_train.shape[0] > 1
        assert x_train.shape[1] > 1

        assert x_test.shape[0] > 1
        assert x_test.shape[1] > 1

        assert y_train.shape[0] > 1
        assert y_test.shape[0] > 1

        assert x_train.shape[0] == y_train.shape[0]
        assert x_test.shape[0] == y_test.shape[0]

        logging.info("SUCCESS: Features created")
    
    except Exception as err:

        logging.error("Feature creation failed")
        raise err


def test_train_models():
    """Test model training."""
    try:
        df = cls.import_data(DATA_PATH)

        df["Churn"] = df["Attrition_Flag"].apply(
            lambda val: 0 if val == "Existing Customer" else 1
        )
        category_columns = [
            "Gender",
            "Education_Level",
            "Marital_Status",
            "Income_Category",
            "Card_Category",
        ]

        df = cls.encoder_helper(
            df,
            category_columns,
            "Churn"
        )

        # prepare data
        x_train, x_test, y_train, y_test = cls.perform_feature_engineering(df, "Churn")
        # call train_models
        cls.train_models(x_train, y_train, x_test, y_test)
        # assert model files + images exist
        pkl_output_files = [os.path.join(MODELS_DIR, "rfc_model.pkl"),os.path.join(MODELS_DIR,"logistic_model.pkl")]
        
        for file in pkl_output_files:
            assert os.path.exists(file)
        
        output_files = [os.path.join(RESULTS_DIR, "feature_importances.png"),os.path.join(RESULTS_DIR,"roc_curve.png"),os.path.join(RESULTS_DIR,"lr_test_report.png"),os.path.join(RESULTS_DIR,"lr_train_report.png"),os.path.join(RESULTS_DIR,"rf_test_report.png"),os.path.join(RESULTS_DIR,"rf_train_report.png")]
        for file in output_files:
            assert os.path.exists(file)

        logging.info("SUCCESS: Output files exist")
    except Exception as err:

        logging.error("Output files don't exist")
        raise err


if __name__ == "__main__":
    '''
    # TODO: ensure logs directory exists
    Path("./logs").mkdir(parents=True, exist_ok=True)
    '''

    test_import()
    test_eda()
    test_encoder_helper()
    test_perform_feature_engineering()
    test_train_models()

    print("Tests completed. Check logs for details.")
