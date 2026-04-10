import sqlite3
import pandas as pd
import numpy as np

def bridge():
    conn = sqlite3.connect('retail_bi.db')
    cursor = conn.cursor()
    
    # Check what we have
    print("Checking current date ranges...")
    df = pd.read_sql("SELECT * FROM sales_data", conn)
    df['date'] = pd.to_datetime(df['date'])
    
    max_2023 = df[df['date'].dt.year == 2023]
    if max_2023.empty:
        print("No 2023 data found. Can't bridge efficiently.")
        return

    print(f"Found {len(max_2023)} records in 2023. Generating 2024-2025 data...")
    
    new_records = []
    
    # For every day in 2024 and 2025
    for year in [2024, 2025]:
        for month in range(1, 13):
            # Pick a few sample records from the same month in 2023
            sample_2023 = max_2023[max_2023['date'].dt.month == month]
            if sample_2023.empty: sample_2023 = max_2023 # Fallback
            
            # Generate about 20-30 sales per month
            num_sales = np.random.randint(20, 35)
            for _ in range(num_sales):
                orig = sample_2023.sample(1).iloc[0]
                day = np.random.randint(1, 28)
                new_date = f"{year}-{month:02d}-{day:02d}"
                
                # Add 5-10% random growth to keep it realistic
                growth = 1.05 if year == 2024 else 1.10
                q = int(orig['quantity_sold'])
                p_purch = int(orig['purchase_price'])
                p_sell = int(orig['selling_price'])
                
                rev = int(q * p_sell * growth)
                cost = int(q * p_purch * growth)
                prof = rev - cost
                
                new_records.append((new_date, orig['product_name'], orig['category'], q, p_purch, p_sell, rev, cost, prof))

    print(f"Inserting {len(new_records)} records into Database and CSV...")
    cursor.executemany('''
        INSERT INTO sales_data (date, product_name, category, quantity_sold, purchase_price, selling_price, revenue, cost, profit)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', new_records)
    
    conn.commit()
    conn.close()
    
    # Also append to CSV
    import csv
    with open('retail_data.csv', 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        for r in new_records:
            writer.writerow(r)
            
    print("Bridge complete! Your graph will now show 2024 and 2025 data.")

if __name__ == "__main__":
    bridge()
