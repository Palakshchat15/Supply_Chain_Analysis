import duckdb
import os
import pandas as pd

def run_etl():
    print("Connecting to DuckDB...")
    con = duckdb.connect(database='supply_chain.duckdb', read_only=False)
    
    print("Loading raw data...")
    df = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin1')
    con.execute("DROP TABLE IF EXISTS raw_data")
    con.execute("CREATE TABLE raw_data AS SELECT * FROM df")
    
    print("Executing SQL cleaning pipeline...")
    cleaning_sql = """
    CREATE OR REPLACE TABLE clean_data AS
    SELECT DISTINCT
        TRIM(UPPER(COALESCE(Type, 'UNKNOWN'))) as transaction_type,
        "Days for shipping (real)" as shipping_days_real,
        "Days for shipment (scheduled)" as shipping_days_scheduled,
        "Benefit per order" as benefit_per_order,
        "Sales per customer" as sales_per_customer,
        TRIM(UPPER(COALESCE("Delivery Status", 'UNKNOWN'))) as delivery_status,
        "Late_delivery_risk" as late_delivery_risk,
        "Category Id" as category_id,
        TRIM(COALESCE("Category Name", 'Unknown')) as category_name,
        TRIM(UPPER(COALESCE("Customer City", 'UNKNOWN'))) as customer_city,
        TRIM(UPPER(COALESCE("Customer Country", 'UNKNOWN'))) as customer_country,
        "Customer Id" as customer_id,
        TRIM(UPPER(COALESCE("Customer Segment", 'UNKNOWN'))) as customer_segment,
        TRIM(UPPER(COALESCE("Customer State", 'UNKNOWN'))) as customer_state,
        "Department Id" as department_id,
        TRIM(COALESCE("Department Name", 'Unknown')) as department_name,
        Latitude as latitude,
        Longitude as longitude,
        TRIM(UPPER(COALESCE(Market, 'UNKNOWN'))) as market,
        TRIM(UPPER(COALESCE("Order City", 'UNKNOWN'))) as order_city,
        TRIM(UPPER(COALESCE("Order Country", 'UNKNOWN'))) as order_country,
        try_strptime("order date (DateOrders)", '%m/%d/%Y %H:%M') as order_date,
        "Order Id" as order_id,
        "Order Item Discount" as order_item_discount,
        "Order Item Discount Rate" as order_item_discount_rate,
        "Order Item Product Price" as order_item_product_price,
        "Order Item Profit Ratio" as order_item_profit_ratio,
        "Order Item Quantity" as order_item_quantity,
        Sales as sales,
        "Order Item Total" as order_item_total,
        "Order Profit Per Order" as order_profit_per_order,
        TRIM(UPPER(COALESCE("Order Region", 'UNKNOWN'))) as order_region,
        TRIM(UPPER(COALESCE("Order State", 'UNKNOWN'))) as order_state,
        TRIM(UPPER(COALESCE("Order Status", 'UNKNOWN'))) as order_status,
        TRIM(COALESCE("Product Name", 'Unknown')) as product_name,
        "Product Price" as product_price,
        try_strptime("Shipping date (DateOrders)", '%m/%d/%Y %H:%M') as shipping_date,
        TRIM(UPPER(COALESCE("Shipping Mode", 'UNKNOWN'))) as shipping_mode
    FROM raw_data
    WHERE 
        Sales >= 0 
        AND "Order Item Quantity" > 0 
        AND "Order Item Product Price" >= 0
        AND "order date (DateOrders)" IS NOT NULL;
    """
    con.execute(cleaning_sql)
    
    print("Exporting clean data to Parquet...")
    con.execute("COPY clean_data TO 'cleaned_data.parquet' (FORMAT PARQUET)")
    
    print("ETL complete. Cleaned data available in supply_chain.duckdb (table: clean_data) and cleaned_data.parquet")

if __name__ == "__main__":
    run_etl()
