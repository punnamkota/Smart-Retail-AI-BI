import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime, timedelta

def generate_retail_dataset():
    np.random.seed(42)
    start_date = datetime(2021, 1, 1)
    end_date = datetime(2023, 12, 31)
    date_range = pd.date_range(start_date, end_date, freq='D')
    
    products = [
        {"name": "Milk 1L", "category": "Dairy", "purchase_price": 40, "selling_price": 50},
        {"name": "Bread", "category": "Dairy", "purchase_price": 20, "selling_price": 30},
        {"name": "Rice 5kg", "category": "Grocery", "purchase_price": 250, "selling_price": 300},
        {"name": "Lentils 1kg", "category": "Grocery", "purchase_price": 80, "selling_price": 110},
        {"name": "Potato Chips", "category": "Snacks", "purchase_price": 15, "selling_price": 20},
        {"name": "Chocolate", "category": "Snacks", "purchase_price": 35, "selling_price": 50},
    ]
    
    data = []
    
    for single_date in date_range:
        # Seasonality factor: Peak in December and January (Festivals, Winter)
        month = single_date.month
        seasonality = 1.0
        if month in [12, 1]:
            seasonality = 1.5
        elif month in [6, 7]:
            seasonality = 0.8 # Low demand in summer
            
        for prod in products:
            # Base probability of sale
            prob = np.random.rand()
            if prob > 0.3: # 70% chance to sell at least something
                base_qty = np.random.poisson(5 if prod["category"] == "Dairy" else 3)
                if base_qty > 0:
                    quantity_sold = int(base_qty * seasonality)
                    if quantity_sold == 0:
                        quantity_sold = 1
                        
                    purchase_price = prod["purchase_price"]
                    selling_price = prod["selling_price"]
                    revenue = quantity_sold * selling_price
                    cost = quantity_sold * purchase_price
                    profit = revenue - cost
                    
                    data.append([
                        single_date.strftime('%Y-%m-%d'),
                        prod["name"],
                        prod["category"],
                        quantity_sold,
                        purchase_price,
                        selling_price,
                        revenue,
                        cost,
                        profit
                    ])
                    
    df = pd.DataFrame(data, columns=[
        "date", "product_name", "category", "quantity_sold", 
        "purchase_price", "selling_price", "revenue", "cost", "profit"
    ])
    
    # Save to CSV
    df.to_csv("retail_data.csv", index=False)
    print(f"Generated {len(df)} rows in retail_data.csv")
    
    # Save to SQLite
    conn = sqlite3.connect("retail_bi.db")
    df.to_sql("sales_data", conn, if_exists="replace", index=False)
    conn.close()
    print("Saved to retail_bi.db table 'sales_data'")

if __name__ == "__main__":
    generate_retail_dataset()
