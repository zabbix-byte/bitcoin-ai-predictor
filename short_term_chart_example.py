#!/usr/bin/env python3
"""
Example script showing how to create a 30-day historical + 15-day prediction chart.
"""

from data_ploter import plot_btc_in_terminal_price
from predictors.prophet import ProphetPredictor, plot_short_term_forecast
from predictors.xgboost_p import XgBoostPredictor
import pandas as pd

def create_short_term_chart(historical_data, predictor_type="prophet"):
    """
    Create a focused chart with 30 days historical + 15 days prediction.
    
    Args:
        historical_data: Your Bitcoin historical data
        predictor_type: "prophet" or "xgboost"
    """
    
    print("🔍 Creating short-term focused chart...")
    print("📊 Showing: 30 days historical + 15 days prediction")
    
    # Generate prediction
    if predictor_type.lower() == "prophet":
        predictor = ProphetPredictor(
            dataset_in_days=historical_data,
            remove_last_30_days=False,  # Don't remove data for real predictions
            use_daily_seasonality=False  # More stable for Bitcoin
        )
    else:  # xgboost
        predictor = XgBoostPredictor(
            dataset_in_days=historical_data,
            remove_last_30_days=False
        )
    
    prediction_df = predictor.get_forecast()
    
    if prediction_df is not None:
        # Method 1: Use the convenience function
        plot_short_term_forecast(
            historical_data=historical_data,
            prediction_df=prediction_df,
            save_path=f"btc_30day_{predictor_type}_forecast.png"
        )
        
        # Method 2: Direct call with days_to_show parameter
        plot_btc_in_terminal_price(
            data=historical_data,
            save_path=f"btc_focused_{predictor_type}_chart.png",
            prediction=prediction_df,
            days_to_show=30  # Show only last 30 days
        )
        
        print(f"✅ {predictor_type.title()} short-term charts created!")
        print(f"   • 30-day view: btc_30day_{predictor_type}_forecast.png")
        print(f"   • Focused view: btc_focused_{predictor_type}_chart.png")
    else:
        print(f"❌ Failed to generate {predictor_type} predictions")

# Example usage function
def example_usage():
    """Example of how to use the short-term chart functionality"""
    
    print("📋 Example usage:")
    print()
    print("# For Prophet predictor with 30-day view:")
    print("predictor = ProphetPredictor(your_data, use_daily_seasonality=False)")
    print("prediction = predictor.get_forecast()")
    print("plot_btc_in_terminal_price(your_data, 'chart.png', prediction, days_to_show=30)")
    print()
    print("# Or use the convenience function:")
    print("plot_short_term_forecast(your_data, prediction, 'short_term_chart.png')")
    print()
    print("🎯 This will show:")
    print("   • Last 30 days of Bitcoin price data")
    print("   • 15 days of future predictions")
    print("   • Clean, focused chart perfect for short-term analysis")

if __name__ == "__main__":
    example_usage()