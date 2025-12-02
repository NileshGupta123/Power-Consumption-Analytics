import pandas as pd
import numpy as np

# --------------------------
# LOAD DATA
# --------------------------
def load_data(path):
    df = pd.read_csv(path)
    return df

# --------------------------
# CLEANING DATA
# --------------------------
def clean_data(df):
    # Fill missing numerical values
    df = df.fillna(df.mean(numeric_only=True))

    # Remove outliers using IQR method
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df = df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]

    return df

# --------------------------
# FEATURE ENGINEERING
# --------------------------
def feature_engineering(df):
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df["hour"] = df["timestamp"].dt.hour
    df["day"] = df["timestamp"].dt.day
    df["month"] = df["timestamp"].dt.month
    df["weekday"] = df["timestamp"].dt.weekday

    df = df.drop(columns=["timestamp"])
    return df
