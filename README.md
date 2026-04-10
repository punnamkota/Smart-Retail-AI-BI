# GEN-AI in Business Intelligence: Research Project

## 📌 Project Overview
This project focuses on building a modern Business Intelligence (BI) pipeline that integrates **Generative AI** with traditional **Statistical Forecasting**. The current implementation establishes the **"Existing System" baseline** using a SARIMA (Seasonal AutoRegressive Integrated Moving Average) model.

The goal is to provide a highly accurate 12-month sales forecast for a retail dataset, which will later be enhanced through Gen-AI conversational analytics.

---

## 🛠️ Current Implementation Status

### 1. Data Processing PipeLine
- **Dataset**: Utilizes the Kaggle *Store Sales - Time Series Forecasting* dataset.
- **Self-Healing Logic**: Implemented a robust data cleaning module that handles corrupted date formats (e.g., `"2013-05-"`) and missing values without crashing.
- **Monthly Aggregation**: Resampled daily retail volatility into a clean monthly view ('M') to reveal stable business trends and seasonal cycles.

### 2. Statistical Forecasting (SARIMA)
- **Stationarity Check**: Performs the Augmented Dickey-Fuller (ADF) test to determine if the data requires differencing.
- **Auto-Optimization**: Uses the `pmdarima` library to automatically select the optimal mathematical parameters `(p, d, q) x (P, D, Q, s)` based on AIC minimization.
- **Seasonality**: Configured for 12-month (Yearly) retail cycles to capture holiday peaks and seasonal troughs.
- **Validation**: Split data into training and testing sets to verify accuracy against real historical values.

### 3. Vanna AI Integration
- **Conversational BI**: Cloned and integrated the **Vanna AI** repository to bridge natural language queries with SQL generation.
- **Database Engine**: Created a local SQLite database (`retail_bi.db`) containing the `sales_history` table for fast, portable querying.
- **Unified Pipeline**: Developed an application-level integration where a natural language query (e.g., *"Show me the monthly sales and forecast the next year"*) triggers the data retrieval and SARIMA forecasting module simultaneously.

---

## 📊 Deliverables & Visuals
Upon execution, the system generates the following:
- **`sales_forecast_report.png`**: A high-resolution graph showing Actual vs. Forecasted sales with a 95% Confidence Interval.
- **Diagnostic Plots**: residual analysis (Standardized residuals, Histogram, QQ-Plot, Correlogram) to verify model health.
- **Performance Table**:
    - **MAE** (Mean Absolute Error)
    - **RMSE** (Root Mean Squared Error)
    - **MAPE** (Mean Absolute Percentage Error - *The "Accuracy" Score*)
    - **AIC Score** (Model Efficiency)

---

## 🚀 Environment Setup

### Prerequisites
- **Python**: 3.11.x
- **OS**: Windows
- **Database Explorer**: [DB Browser for SQLite](https://sqlitebrowser.org/dl/) (for visual data inspection)

### Installation
The environment is set up with the following core dependencies:
```bash
pip install pandas numpy matplotlib statsmodels pmdarima vanna
```

### Running the System
To execute the combined Vanna + SARIMA pipeline:
```bash
python vanna_sarima_integration.py
```

---

## 📂 Project Structure
- `vanna_repo/`: Cloned repository of the Vanna AI framework.
- `train.csv`: Raw retail sales data.
- `retail_bi.db`: The SQLite database containing processed sales data.
- `vanna_sarima_integration.py`: The main entry point for the AI+Forecasting pipeline.
- `view_db_data.py`: A utility script to quickly inspect the database contents.
- `sales_forecast_report.png`: The output visualization of the 12-month prediction.

---

## 🎯 Next Research Steps
- **Gen-AI Enhancement**: Integrating LLMs to provide "Why" behind the forecast (e.g., *"Sales are up because of the holiday cluster in December"*).
- **Anomaly Detection**: Using Generative AI to identify and explain outliers that traditional SARIMA might miss.
