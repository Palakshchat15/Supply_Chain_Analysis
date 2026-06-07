# Supply Chain Data Analysis Project

This repository contains an end-to-end data analysis portfolio project built with **DuckDB** and **Streamlit**. It processes the DataCo Supply Chain dataset to uncover actionable insights regarding Sales, Delivery Risks, and Potential Fraud.

## Project Architecture

1. **Data Ingestion & Cleaning (DuckDB):** The raw `DataCoSupplyChainDataset.csv` is loaded using a robust SQL pipeline via `duckdb`. Dates are standardized, column headers are cleaned, and data is exported to `.parquet` format for fast querying.
2. **In-Depth Analysis (`analysis.py`):** A statistical analysis script that performs Chi-Square tests, correlation mapping, RFM segmentation, **Advanced Cohort Retention Analysis**, **Pareto (80/20) Analysis**, and **Sales Forecasting**. It generates visual reports in the `eda_plots/` folder and data reports in CSV format.
3. **Dashboard Analytics (`app.py`):** An interactive web application built with Streamlit and Plotly that provides high-level metrics and exploratory visualizations.

## Prerequisites

Install the necessary python dependencies before running the project:
```bash
pip install -r requirements.txt
```

## Usage

1. **Run the ETL Pipeline:**
   This will create a `supply_chain.duckdb` database file and a `cleaned_data.parquet` output file.
   ```bash
   python etl.py
   ```

2. **Run Statistical Analysis:**
   Generates statistical reports and visualizations in the `eda_plots/` directory.
   ```bash
   python analysis.py
   ```

3. **Launch the Dashboard:**
   Start the interactive analytics dashboard.
   ```bash
   streamlit run app.py
   ```

## Features
- **Sales Overview:** Tracks key revenue metrics, order volumes, and top-performing regions and categories.
- **Delivery Risk Management:** Visualizes the proportion of late deliveries and compares scheduled vs. actual shipping days.
- **Fraud Detection:** Isolates fraudulent transactions, allowing analysis by region and transaction type.
