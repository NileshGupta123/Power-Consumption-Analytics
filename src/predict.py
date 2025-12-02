import joblib
import pandas as pd
from src.preprocess import feature_engineering


def load_model(model_path):
    return joblib.load(model_path)


def prepare_input(data_dict):
    """
    data_dict example:
    {
        "timestamp": "2024-01-05 14:00",
        "temperature": 25.5,
        "humidity": 45,
        "appliance_usage": 180
    }
    """
    df = pd.DataFrame([data_dict])
    df = feature_engineering(df)
    return df


def predict_power(model, input_df):
    prediction = model.predict(input_df)
    return prediction[0]


if __name__ == "__main__":
    model_path = "../models/power_model.pkl"

    # Load trained model
    model = load_model(model_path)

    # Example input
    sample_data = {
        "timestamp": "2024-02-01 15:00",
        "temperature": 27.5,
        "humidity": 48,
        "appliance_usage": 190
    }

    # Prepare & predict
    input_df = prepare_input(sample_data)
    result = predict_power(model, input_df)

    print("🔋 Predicted Power Consumption:", round(result, 2), "units")
