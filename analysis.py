import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import os

PLOT_DIR = 'eda_plots'
if not os.path.exists(PLOT_DIR):
    os.makedirs(PLOT_DIR)

def load_data():
    print("--- Loading Cleaned Data ---")
    df = pd.read_parquet('cleaned_data.parquet')
    print(f"Data loaded successfully. Shape: {df.shape}\n")
    return df

def statistical_summary(df):
    print("--- Generating Statistical Summary ---")
    summary = df[['sales', 'benefit_per_order', 'shipping_days_real', 'order_item_discount']].describe()
    print(summary)
    summary.to_csv('eda_summary_stats.csv')
    print("\nSummary statistics saved to eda_summary_stats.csv\n")

def correlation_analysis(df):
    print("--- Performing Correlation Analysis ---")
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', fmt=".2f")
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/correlation_matrix.png')
    plt.close()
    
    discount_late_corr = df['order_item_discount'].corr(df['late_delivery_risk'])
    print(f"Correlation between Discount and Late Delivery Risk: {discount_late_corr:.4f}")
    
    sales_benefit_corr = df['sales'].corr(df['benefit_per_order'])
    print(f"Correlation between Sales and Benefit: {sales_benefit_corr:.4f}\n")

def late_delivery_deep_dive(df):
    print("--- Late Delivery Risk Deep Dive ---")
    
    late_by_mode = df.groupby('shipping_mode')['late_delivery_risk'].mean().sort_values(ascending=False)
    print("Probability of Late Delivery by Shipping Mode:")
    print(late_by_mode)
    
    plt.figure(figsize=(10, 6))
    late_by_mode.plot(kind='bar', color='skyblue')
    plt.title('Late Delivery Risk by Shipping Mode')
    plt.ylabel('Mean Late Risk (0 to 1)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/late_risk_by_mode.png')
    plt.close()

    contingency_table = pd.crosstab(df['shipping_mode'], df['late_delivery_risk'])
    chi2, p, dof, ex = stats.chi2_contingency(contingency_table)
    print(f"\nChi-Square Test (Shipping Mode vs Late Risk):")
    print(f"Chi2 Statistic: {chi2:.4f}, P-value: {p:.4e}")
    if p < 0.05:
        print("Insight: Shipping Mode has a statistically significant impact on Late Delivery Risk.")
    else:
        print("Insight: No statistically significant impact found.")
    print("")

def profitability_analysis(df):
    print("--- Profitability & Margins Analysis ---")
    
    temp_df = df[df['sales'] > 0].copy()
    temp_df['profit_margin'] = temp_df['benefit_per_order'] / temp_df['sales']
    
    cat_margin = temp_df.groupby('category_name')['profit_margin'].mean().sort_values(ascending=False).head(10)
    print("Top 10 Categories by Mean Profit Margin:")
    print(cat_margin)
    
    plt.figure(figsize=(12, 6))
    cat_margin.plot(kind='barh', color='salmon')
    plt.title('Top 10 Categories by Profit Margin')
    plt.xlabel('Mean Profit Margin')
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/top_margins_by_category.png')
    plt.close()

def temporal_analysis(df):
    print("--- Temporal Sales Trends ---")
    
    df['order_date'] = pd.to_datetime(df['order_date'])
    
    monthly_sales = df.set_index('order_date').resample('M')['sales'].sum()
    
    plt.figure(figsize=(14, 7))
    monthly_sales.plot(marker='o', linestyle='-')
    plt.title('Monthly Total Sales Trend')
    plt.xlabel('Date')
    plt.ylabel('Total Sales ($)')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/monthly_sales_trend.png')
    plt.close()
    
    print("Monthly sales trend plot generated.\n")

def distribution_analysis(df):
    print("--- Performing Distribution Analysis ---")
    
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    sns.histplot(df['sales'], bins=50, kde=True, color='blue')
    plt.title('Distribution of Sales')
    
    plt.subplot(1, 2, 2)
    sns.histplot(df['benefit_per_order'], bins=50, kde=True, color='green')
    plt.title('Distribution of Profit')
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/sales_profit_dist.png')
    plt.close()

    plt.figure(figsize=(12, 6))
    sns.boxplot(x='market', y='benefit_per_order', data=df)
    plt.title('Profit Distribution by Market')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/profit_by_market_boxplot.png')
    plt.close()
    
    print("Distribution plots generated.\n")

def rfm_segmentation(df):
    print("--- Performing RFM Segmentation ---")
    
    df['order_date'] = pd.to_datetime(df['order_date'])
    
    reference_date = df['order_date'].max() + pd.Timedelta(days=1)
    
    rfm = df.groupby('customer_id').agg({
        'order_date': lambda x: (reference_date - x.max()).days,
        'order_id': 'nunique',
        'sales': 'sum'
    }).reset_index()
    
    rfm.columns = ['customer_id', 'recency', 'frequency', 'monetary']
    
    rfm['R_score'] = pd.qcut(rfm['recency'], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm['F_score'] = pd.qcut(rfm['frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm['M_score'] = pd.qcut(rfm['monetary'], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    
    rfm['RFM_Total_Score'] = rfm['R_score'] + rfm['F_score'] + rfm['M_score']
    
    def segment_customer(row):
        total = row['RFM_Total_Score']
        if total >= 13: return 'Champions'
        if total >= 10: return 'Loyal'
        if total >= 8:  return 'Potential'
        if total >= 5:  return 'At Risk'
        return 'Lost'

    rfm['segment'] = rfm.apply(segment_customer, axis=1)
    
    print(f"RFM segments summary:\n{rfm['segment'].value_counts().sort_index()}\n")
    
    rfm.to_csv('rfm_segments.csv', index=False)
    
    plt.figure(figsize=(10, 6))
    segment_counts = rfm['segment'].value_counts().sort_index()
    segment_counts.plot(kind='pie', autopct='%1.1f%%', cmap='Set3', startangle=140)
    plt.title('Customer Segments (RFM Score Sum)')
    plt.ylabel('')
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/rfm_segments_pie.png')
    plt.close()
    
    print("RFM segmentation complete and pie chart generated.\n")

def perform_cohort_analysis(df):
    print("--- Performing Advanced Cohort Analysis ---")
    
    cohort_df = df.copy()
    
    cohort_df['order_month'] = cohort_df['order_date'].dt.to_period('M')
    
    cohort_df['cohort_month'] = cohort_df.groupby('customer_id')['order_date'].transform('min').dt.to_period('M')
    
    cohort_df['cohort_index'] = (cohort_df['order_month'] - cohort_df['cohort_month']).apply(lambda x: x.n)
    
    cohort_data = cohort_df.groupby(['cohort_month', 'cohort_index'])['customer_id'].nunique().reset_index()
    
    cohort_matrix = cohort_data.pivot(index='cohort_month', columns='cohort_index', values='customer_id')
    
    cohort_size = cohort_matrix.iloc[:, 0]
    retention = cohort_matrix.divide(cohort_size, axis=0)
    
    retention.to_csv('cohort_retention_matrix.csv')
    
    plt.figure(figsize=(20, 12))
    sns.heatmap(retention, annot=True, fmt='.1%', cmap='YlGnBu', vmin=0.0, vmax=0.15)
    plt.title('Monthly Customer Retention Heatmap')
    plt.xlabel('Months Since First Purchase')
    plt.ylabel('First Purchase Month (Cohort)')
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/cohort_retention_heatmap.png')
    plt.close()
    
    print("Cohort retention analysis complete. Heatmap saved to 'eda_plots/'.\n")

def pareto_analysis(df):
    print("--- Performing Pareto Analysis (80/20 Rule) ---")
    
    product_sales = df.groupby('product_name')['sales'].sum().reset_index()
    product_sales = product_sales.sort_values(by='sales', ascending=False)
    
    product_sales['cum_sales'] = product_sales['sales'].cumsum()
    product_sales['cum_perc'] = 100 * product_sales['cum_sales'] / product_sales['sales'].sum()
    
    fig, ax1 = plt.subplots(figsize=(14, 8))
    
    ax1.bar(product_sales['product_name'].head(20), product_sales['sales'].head(20), color='skyblue')
    ax1.set_ylabel('Sales ($)', color='skyblue')
    ax1.tick_params(axis='y', labelcolor='skyblue')
    plt.xticks(rotation=90)
    
    ax2 = ax1.twinx()
    ax2.plot(product_sales['product_name'].head(20), product_sales['cum_perc'].head(20), color='red', marker='D', ms=7)
    ax2.axhline(80, color='green', linestyle='--', label='80% Cutoff')
    ax2.set_ylabel('Cumulative Percentage (%)', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.set_ylim(0, 110)
    
    plt.title('Pareto Analysis: Top 20 Products (80/20 Rule)')
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/pareto_analysis.png')
    plt.close()
    
    pareto_80 = product_sales[product_sales['cum_perc'] <= 80]
    print(f"Number of products accounting for 80% of sales: {len(pareto_80)} out of {len(product_sales)}")
    print(f"Top 5 Products: {', '.join(product_sales['product_name'].head(5).tolist())}\n")

def sales_forecasting(df):
    print("--- Performing Sales Forecasting (Next 12 Months) ---")
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    
    train_df = df[df['order_date'] < '2017-10-01'].copy()
    
    monthly_series = train_df.set_index('order_date').resample('ME')['sales'].sum()
    
    try:
        model = ExponentialSmoothing(monthly_series, seasonal_periods=12, trend='add', seasonal='add').fit()
        forecast = model.forecast(12)
        
        plt.figure(figsize=(14, 7))
        plt.plot(monthly_series.index, monthly_series, label='Historical Sales (Pre-Gap)', color='blue')
        plt.plot(forecast.index, forecast, label='12-Month Forecast', color='red', linestyle='--')
        
        gap_df = df[df['order_date'] >= '2017-10-01'].copy()
        if not gap_df.empty:
            gap_series = gap_df.set_index('order_date').resample('ME')['sales'].sum()
            plt.plot(gap_series.index, gap_series, label='Actual Data (With Market Gaps)', color='gray', alpha=0.3)

        plt.title('Sales Forecasting: Holt-Winters Exponential Smoothing')
        plt.xlabel('Date')
        plt.ylabel('Sales ($)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f'{PLOT_DIR}/sales_forecast.png')
        plt.close()
        
        print(f"Sales forecast generated. Predicted Sales for next month: ${forecast.iloc[0]:,.2f}\n")
    except Exception as e:
        print(f"Could not generate forecast: {e}\n")

def run_analysis():
    df = load_data()
    statistical_summary(df)
    correlation_analysis(df)
    late_delivery_deep_dive(df)
    profitability_analysis(df)
    temporal_analysis(df)
    distribution_analysis(df)
    rfm_segmentation(df)
    perform_cohort_analysis(df)
    pareto_analysis(df)
    sales_forecasting(df)
    print("EDA Complete. All reports and plots generated in 'eda_plots/' folder.")

if __name__ == "__main__":
    run_analysis()
