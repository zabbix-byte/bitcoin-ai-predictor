#!/usr/bin/env python3
"""
Test script to compare Prophet predictions with and without daily seasonality.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from predictors.prophet import ProphetPredictor
from data_ploter import plot_btc_in_terminal_price

def create_sample_data():
    """Create sample Bitcoin data for testing"""
    # Create realistic Bitcoin price data
    base_date = datetime(2025, 3, 1)  # Start 6 months ago
    base_price = 60000
    
    data = []
    for i in range(180):  # 6 months of data
        date_str = (base_date + timedelta(days=i)).strftime('%Y-%m-%d')
        
        # Add some realistic trends and volatility
        trend = i * 300  # Gradual upward trend
        volatility = np.random.normal(0, base_price * 0.03)  # 3% daily volatility
        weekly_cycle = 2000 * np.sin(i * 2 * np.pi / 7)  # Weekly pattern
        
        price = base_price + trend + volatility + weekly_cycle
        
        data.append({
            'date': date_str,
            'close': max(price, 30000),  # Ensure positive prices
            'high': price * 1.02,
            'low': price * 0.98,
            'open': price * 1.01,
            'volume': 1000000 + np.random.randint(-200000, 200000)
        })
    
    return pd.DataFrame(data)

def test_both_configurations():
    """Test Prophet with and without daily seasonality"""
    print("🔬 Testing Prophet configurations...")
    
    # Create sample data
    import numpy as np
    np.random.seed(42)  # For reproducible results
    data = create_sample_data()
    
    print(f"📊 Created {len(data)} days of sample Bitcoin data")
    
    # Test without daily seasonality (default)
    print("\n" + "="*50)
    print("🚫 Testing WITHOUT daily seasonality")
    print("="*50)
    
    prophet_no_daily = ProphetPredictor(
        dataset_in_days=data, 
        remove_last_30_days=False,
        use_daily_seasonality=False
    )
    forecast_no_daily = prophet_no_daily.get_forecast()
    
    if forecast_no_daily is not None:
        print(f"✅ Forecast without daily seasonality:")
        print(f"   • Start: ${forecast_no_daily['close'].iloc[0]:,.2f}")
        print(f"   • End: ${forecast_no_daily['close'].iloc[-1]:,.2f}")
        print(f"   • Range: ${forecast_no_daily['close'].min():,.2f} - ${forecast_no_daily['close'].max():,.2f}")
    
    # Test with daily seasonality
    print("\n" + "="*50)
    print("✅ Testing WITH daily seasonality")
    print("="*50)
    
    prophet_with_daily = ProphetPredictor(
        dataset_in_days=data, 
        remove_last_30_days=False,
        use_daily_seasonality=True
    )
    forecast_with_daily = prophet_with_daily.get_forecast()
    
    if forecast_with_daily is not None:
        print(f"✅ Forecast with daily seasonality:")
        print(f"   • Start: ${forecast_with_daily['close'].iloc[0]:,.2f}")
        print(f"   • End: ${forecast_with_daily['close'].iloc[-1]:,.2f}")
        print(f"   • Range: ${forecast_with_daily['close'].min():,.2f} - ${forecast_with_daily['close'].max():,.2f}")
    
    # Compare volatility and trends
    print("\n" + "="*50)
    print("📈 COMPARISON")
    print("="*50)
    
    if forecast_no_daily is not None and forecast_with_daily is not None:
        vol_no_daily = forecast_no_daily['close'].std()
        vol_with_daily = forecast_with_daily['close'].std()
        
        print(f"📊 Volatility comparison:")
        print(f"   • Without daily seasonality: ${vol_no_daily:,.2f}")
        print(f"   • With daily seasonality: ${vol_with_daily:,.2f}")
        
        trend_no_daily = forecast_no_daily['close'].iloc[-1] - forecast_no_daily['close'].iloc[0]
        trend_with_daily = forecast_with_daily['close'].iloc[-1] - forecast_with_daily['close'].iloc[0]
        
        print(f"📈 30-day trend comparison:")
        print(f"   • Without daily seasonality: ${trend_no_daily:,.2f}")
        print(f"   • With daily seasonality: ${trend_with_daily:,.2f}")
        
        print(f"\n💡 Recommendation:")
        if abs(trend_no_daily) < abs(trend_with_daily) and vol_no_daily < vol_with_daily:
            print("   🏆 WITHOUT daily seasonality seems more stable for Bitcoin")
        elif abs(trend_with_daily) < abs(trend_no_daily) and vol_with_daily < vol_no_daily:
            print("   🏆 WITH daily seasonality seems more stable for Bitcoin")
        else:
            print("   ⚖️  Both configurations have trade-offs. Test with your real data!")

if __name__ == "__main__":
    test_both_configurations()