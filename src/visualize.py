import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.preprocess import load_data, clean_data, feature_engineering



# -----------------------------------
# LOAD & PREPARE DATA FOR VISUALS
# -----------------------------------
def prepare_data(path):
    df = load_data(path)
    df = clean_data(df)
    df = feature_engineering(df)
    return df


# -----------------------------------
# 1️⃣ CORRELATION HEATMAP
# -----------------------------------
def plot_correlation(df):
    plt.figure(figsize=(8, 5))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()


# -----------------------------------
# 2️⃣ POWER CONSUMPTION TREND
# -----------------------------------
def plot_power_trend(df):
    plt.figure(figsize=(10, 5))
    plt.plot(df["power_consumption"])
    plt.title("Power Consumption Trend Over Time")
    plt.xlabel("Row Index")
    plt.ylabel("Power Consumption")
    plt.grid(True)
    plt.show()


# -----------------------------------
# 3️⃣ FEATURE IMPORTANCE
# -----------------------------------
def plot_feature_importance(model, feature_names):
    import numpy as np

    importance = model.feature_importances_
    sorted_idx = np.argsort(importance)

    plt.figure(figsize=(8, 5))
    plt.barh(range(len(importance)), importance[sorted_idx], align='center')
    plt.yticks(range(len(importance)), [feature_names[i] for i in sorted_idx])
    plt.title("Feature Importance")
    plt.xlabel("Importance Score")
    plt.show()


if __name__ == "__main__":
    df = prepare_data("../data/power_consumption.csv")
    plot_correlation(df)
    plot_power_trend(df)
