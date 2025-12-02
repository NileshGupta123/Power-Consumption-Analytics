# 🔌 Power Consumption Analytics — Data Science Project  
**Technologies:** Python, Pandas, Scikit-learn, Matplotlib, Seaborn  
**Model:** Random Forest Regressor  
**Accuracy:** R² = 0.97  

---

## 📊 Project Overview  
This project analyzes energy consumption patterns using machine learning.  
It includes:

- Data cleaning & preprocessing  
- Feature engineering  
- Exploratory Data Analysis (EDA)  
- Regression model for predicting power usage  
- Feature importance visualization  
- Real-time predictions using a trained model  

The goal is to understand which factors most influence power consumption and build a model capable of accurate predictions.

---

## 📂 Folder Structure  
```
Power-Consumption-Analytics/
│
├── data/
│   └── power_consumption.csv
│
├── models/
│   └── power_model.pkl
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   ├── visualize.py
│   ├── predict.py
│   └── generate_dataset.py
│
└── main.py
└── README.md
```

---

## 🧼 **1. Data Preprocessing**  
Implemented in `src/preprocess.py`:

- Handling missing values  
- Outlier removal using IQR  
- Timestamp feature extraction  
  - hour  
  - day  
  - month  
  - weekday  

This ensures the dataset is clean and machine-learning-ready.

---

## 📈 **2. Exploratory Data Analysis (EDA)**  
Implemented in `src/visualize.py`:

- Correlation heatmap  
- Power consumption trends  
- Feature importance visualization  

These plots help identify relationships between temperature, humidity, appliance usage, and energy consumption.

---

## 🤖 **3. Machine Learning Model**  
Implemented in `src/train_model.py`.

- Model: **Random Forest Regressor**
- Achieved **R² Score: 0.97**
- MAE and RMSE show strong predictive performance
- Model saved as: `models/power_model.pkl`

---

## 🔮 **4. Making Predictions**  
Implemented in `src/predict.py`.

You can make predictions on new data:

```python
sample_data = {
    "timestamp": "2024-02-01 15:00",
    "temperature": 27.5,
    "humidity": 48,
    "appliance_usage": 190
}
```

Run:

```
python src/predict.py
```

---

## 🧰 **5. Generate Synthetic Dataset**  
To create a realistic dataset with multiple days & variations:

```
python src/generate_dataset.py
```

This regenerates `power_consumption.csv` with 1000+ realistic rows.

---

## ▶️ How to Run the Project  
### **1. Install dependencies**
```
pip install -r requirements.txt
```

### **2. Train the model**
```
python main.py
```

### **3. Generate visualizations**
```
python src/visualize.py
```

### **4. Make predictions**
```
python src/predict.py
```

---

## ⭐ Key Insights
- Temperature & humidity significantly impact power consumption  
- Appliance usage strongly affects energy demand  
- Regression model achieves high accuracy with engineered features  
- Feature importance shows meaningful real-world relationships  

---

## 🏁 Conclusion  
This project demonstrates a complete data science workflow — from data preprocessing to model deployment. The insights and predictions can help optimize energy usage and build smart-energy applications.

---

## 👤 Author  
**Nilesh Gupta**  
Data Science & AI Enthusiast  
