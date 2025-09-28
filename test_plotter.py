#!/usr/bin/env python3
"""
Test script for the updated plot_btc_in_terminal_price function with prediction support.
"""

import pandas as pd
from datetime import datetime, timedelta
from data_ploter import plot_btc_in_terminal_price

# Create sample historical data
historical_data = []
base_date = datetime(2025, 9, 1)
base_price = 60000

for i in range(10):
    date_str = (base_date + timedelta(days=i)).strftime('%Y-%m-%d')
    price = base_price + (i * 1000) + (i % 3 * 500)  # Some variation
    
    historical_data.append({
        'date': date_str,
        'close': price,
        'high': price + 500,
        'low': price - 300,
        'open': price - 100,
        'volume': 1000000
    })

# Create sample prediction data
prediction_dates = []
prediction_prices = []
for i in range(5):
    pred_date = base_date + timedelta(days=10 + i)
    pred_price = base_price + 10000 + (i * 800)
    prediction_dates.append(pred_date.strftime('%Y-%m-%d'))
    prediction_prices.append(pred_price)

prediction_df = pd.DataFrame({
    'date': prediction_dates,
    'close': prediction_prices
})

print("Testing plot_btc_in_terminal_price with prediction data...")
print(f"Historical data points: {len(historical_data)}")
print(f"Prediction data points: {len(prediction_df)}")

# Test the function
plot_btc_in_terminal_price(
    data=historical_data,
    save_path="test_chart_with_prediction.png",
    prediction=prediction_df
)

print("Test completed!")