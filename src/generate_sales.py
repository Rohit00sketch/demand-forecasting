import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_data():
    print("Generating retail sales data...")
    
    # Setup: 2 Years of data for 5 Stores and 5 Items
    dates = pd.date_range(start='2023-01-01', end=datetime.now())
    data = []
    
    stores = ['Store_A', 'Store_B', 'Store_C']
    items = ['Laptop', 'Mouse', 'Monitor']
    
    for store in stores:
        for item in items:
            # Base demand varies by item
            base_demand = 50 if item == 'Laptop' else 200
            if item == 'Monitor': base_demand = 80
            
            for date in dates:
                # 1. Seasonality: Higher on weekends (5=Sat, 6=Sun)
                is_weekend = date.weekday() >= 5
                seasonality = 1.3 if is_weekend else 1.0
                
                # 2. Trend: Slight growth over time
                days_passed = (date - dates[0]).days
                trend = 1 + (days_passed * 0.0005) # 0.05% growth per day
                
                # 3. Noise: Random daily fluctuation
                noise = random.uniform(0.8, 1.2)
                
                # Calculate Sales
                sales = int(base_demand * seasonality * trend * noise)
                
                data.append([date, store, item, sales])
                
    df = pd.DataFrame(data, columns=['ds', 'store_id', 'item_id', 'y'])
    
    # Save to CSV
    df.to_csv('sales_data.csv', index=False)
    print(f"Generated {len(df)} rows of sales data.")

if __name__ == "__main__":
    generate_data()