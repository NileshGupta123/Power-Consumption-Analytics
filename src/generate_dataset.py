import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def generate_dataset(rows=1000):
    timestamps = []
    temperature = []
    humidity = []
    appliance_usage = []
    power_consumption = []

    start_time = datetime(2024, 1, 1, 0, 0)

    for i in range(rows):
        # Timestamp
        ts = start_time + timedelta(hours=i)
        timestamps.append(ts)

        # Temperature (Simulate day/night variation)
        temp = 18 + 10 * np.sin(i / 24 * 2 * np.pi) + np.random.uniform(-1, 1)
        temperature.append(round(temp, 2))

        # Humidity pattern
        hum = 50 + 10 * np.cos(i / 24 * 2 * np.pi) + np.random.uniform(-2, 2)
        humidity.append(round(hum, 2))

        # Appliance usage pattern
        usage = np.random.randint(80, 250)
        appliance_usage.append(usage)

        # Power Consumption (Core Relationship)
        power = usage * 1.5 + temp * 5 + hum * 2 + np.random.uniform(-20, 20)
        power_consumption.append(round(power, 2))

    df = pd.DataFrame({
        "timestamp": timestamps,
        "temperature": temperature,
        "humidity": humidity,
        "appliance_usage": appliance_usage,
        "power_consumption": power_consumption
    })

    df.to_csv("data/power_consumption.csv", index=False)
    print(f"Generated dataset with {rows} rows at 'data/power_consumption.csv'")


if __name__ == "__main__":
    generate_dataset(1000)
