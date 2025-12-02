import os
from src.train_model import train_model
from src.visualize import prepare_data, plot_feature_importance
import joblib

def main():
    data_path = "data/power_consumption.csv"
    model_path = "models/power_model.pkl"

    if not os.path.exists(data_path):
        print("❌ Dataset not found!")
        return

    print("🚀 Starting Power Consumption Analytics Project...")
    train_model(data_path, model_path)

    print("📊 Generating Feature Importance Plot...")

    # Load model
    model = joblib.load(model_path)

    # Prepare data for feature names
    df = prepare_data(data_path)
    feature_names = df.drop("power_consumption", axis=1).columns

    # Plot feature importance
    plot_feature_importance(model, feature_names)

    print("✅ Project completed successfully!")

if __name__ == "__main__":
    main()
