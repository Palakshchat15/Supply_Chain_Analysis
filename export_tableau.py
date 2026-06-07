import pandas as pd
import os

def prepare_tableau_file():
    print("--- Preparing Final Tableau CSV ---")
    
    if not os.path.exists('cleaned_data.parquet'):
        print("Error: cleaned_data.parquet not found. Run etl.py first.")
        return
        
    if not os.path.exists('rfm_segments.csv'):
        print("Error: rfm_segments.csv not found. Run analysis.py first.")
        return

    print("Loading cleaned data and RFM segments...")
    df = pd.read_parquet('cleaned_data.parquet')
    rfm = pd.read_csv('rfm_segments.csv')
    
    rfm_subset = rfm[['customer_id', 'segment', 'RFM_Total_Score', 'R_score', 'F_score', 'M_score']]
    
    print("Merging datasets...")
    final_df = pd.merge(df, rfm_subset, on='customer_id', how='left')
    
    output_file = 'tableau_ready_data.csv'
    print(f"Exporting to {output_file}...")
    final_df.to_csv(output_file, index=False)
    
    print("\nSuccess! Your data is ready for Tableau.")
    print(f"File: {os.path.abspath(output_file)}")

if __name__ == "__main__":
    prepare_tableau_file()
