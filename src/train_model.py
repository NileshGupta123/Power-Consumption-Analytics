import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from src.preprocess import load_data, clean_data, feature_engineering



# --------------------------
# TRAINING FUNCTION
# --------------------------
def train_model(data_path, model_path):
    
    # Load data
    df = load_data(data_path)

    # Clean data
    df = clean_data(df)

    # Feature engineering
    df = feature_engineering(df)

    # Define features and target
    X = df.drop("power_consumption", axis=1)
    y = df["power_consumption"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model
    model = RandomForestRegressor(random_state=42)
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Evaluation
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("Model Training Completed!")
    print(f"R2 Score: {r2:.3f}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")

    # Save model
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    train_model(
        data_path="../data/power_consumption.csv",
        model_path="../models/power_model.pkl"
    )
