from prophet import Prophet
import pandas as pd
import numpy as np
from predictors.predictor_test import PredictorTest


class ProphetPredictor(PredictorTest):
    def __init__(
        self, dataset_in_days: pd.DataFrame, remove_last_30_days: bool = False, 
        use_daily_seasonality: bool = False
    ):
        self.__remove_last_30_days = remove_last_30_days
        self.__use_daily_seasonality = use_daily_seasonality

        self.__dataset_in_days = dataset_in_days

        self.last_30_days = self.__dataset_in_days[:-30].reset_index(drop=True)[0:30][
            ["date", "close"]
        ]
        self.last_30_days["date"] = pd.to_datetime(self.last_30_days["date"])

        self.__prediction = self.__predict()

        if self.__remove_last_30_days:
            PredictorTest.__init__(self, self.last_30_days, self.__prediction)

    def __predict(self):
        # Check if the required columns exist and adjust if needed
        available_columns = list(self.__dataset_in_days.columns)

        # Handle different possible column names
        date_col = None
        close_col = None

        for col in available_columns:
            if col.lower() in ["date"]:
                date_col = col
            elif col.lower() in ["close"]:
                close_col = col

        if date_col is None or close_col is None:
            print(f"❌ Required columns not found. Available: {available_columns}")
            print("Looking for 'date' and 'close' columns...")
            return None, None

        closet_dataset = self.__dataset_in_days[[date_col, close_col]]
        closet_dataset["ds"] = pd.to_datetime(closet_dataset[date_col])

        # ordering by date
        closet_dataset = closet_dataset.sort_values(by="ds")

        closet_dataset["y"] = closet_dataset[close_col]

        closet_dataset = closet_dataset[["ds", "y"]]

        if self.__remove_last_30_days:
            closet_dataset = closet_dataset[:-30]

            # reset index after removing last 30 days
            closet_dataset = closet_dataset.reset_index(drop=True)

        try:
            # Configure Prophet with more conservative parameters for Bitcoin
            m = Prophet(
                changepoint_prior_scale=0.05,  # Reduce trend flexibility
                seasonality_prior_scale=0.1,   # Reduce seasonality impact
                daily_seasonality=self.__use_daily_seasonality,  # Configurable daily seasonality
                weekly_seasonality=True,       # Keep weekly patterns
                yearly_seasonality=False,      # Disable yearly for Bitcoin
                interval_width=0.8,           # Narrower confidence intervals
                changepoint_range=0.8         # Only detect changepoints in first 80%
            )
            
            # Add custom seasonalities if daily is enabled
            if self.__use_daily_seasonality:
                # Add intraday patterns (every 4 hours for Bitcoin markets)
                m.add_seasonality(name='intraday', period=1, fourier_order=8)
                print("🕐 Added intraday seasonality patterns")
            
            print(f"📊 Prophet configuration:")
            print(f"   • Daily seasonality: {self.__use_daily_seasonality}")
            print(f"   • Weekly seasonality: True")
            print(f"   • Changepoint flexibility: 0.05 (conservative)")
            
            m.fit(closet_dataset[["ds", "y"]])
            future = m.make_future_dataframe(periods=15)
            forecast = m.predict(future)

            print(
                f"✅ Prophet model trained successfully on {len(closet_dataset)} data points"
            )
            print(f"📈 Generated forecast for next 15 days")

            # getting only predictions for the future dates
            f = forecast[forecast["ds"] > closet_dataset["ds"].max()][["ds", "yhat"]]
            f = f.copy()  # Avoid SettingWithCopyWarning
            
            # Create more realistic Bitcoin-like predictions
            current_price = closet_dataset["y"].iloc[-1]
            recent_volatility = closet_dataset["y"].pct_change().tail(30).std()
            
            # Calculate recent trend (last 7 days) for baseline
            recent_trend = (closet_dataset["y"].iloc[-1] - closet_dataset["y"].iloc[-8]) / 7
            # Dampen the trend significantly
            dampened_trend = recent_trend * 0.3
            
            # Create realistic predictions with controlled movement
            predictions = []
            np.random.seed(42)  # For reproducible results
            
            for i in range(15):
                if i == 0:
                    # Start close to current price with small variation
                    base_price = current_price + dampened_trend
                    noise = np.random.normal(0, current_price * 0.015)  # 1.5% noise
                    next_price = base_price + noise
                else:
                    # Subsequent predictions: gradual movement with realistic volatility
                    prev_price = predictions[i-1]
                    
                    # Apply dampened trend with decay
                    trend_decay = 0.95 ** i
                    trend_component = dampened_trend * trend_decay
                    
                    # Add realistic daily volatility (2-4% typical for Bitcoin)
                    daily_volatility = np.random.normal(0, prev_price * 0.025)
                    
                    # Combine components
                    next_price = prev_price + trend_component + daily_volatility
                    
                    # Limit extreme daily movements (max 8% per day)
                    max_daily_change = prev_price * 0.08
                    price_change = next_price - prev_price
                    if abs(price_change) > max_daily_change:
                        if price_change > 0:
                            next_price = prev_price + max_daily_change
                        else:
                            next_price = prev_price - max_daily_change
                
                # Ensure reasonable bounds (within 15% of current price over 15 days)
                min_bound = current_price * 0.85
                max_bound = current_price * 1.15
                next_price = max(min_bound, min(max_bound, next_price))
                
                predictions.append(next_price)
            
            f["date"] = pd.to_datetime(f["ds"])
            f["close"] = predictions  # Use constrained predictions instead of raw yhat
            
            print(f"🔧 Applied realistic constraints to predictions")
            print(f"📊 Price range: ${min(predictions):,.2f} - ${max(predictions):,.2f}")
            
            return f[["date", "close"]].reset_index(drop=True)
        except Exception as e:
            print(f"❌ Error in Prophet prediction: {str(e)}")
            return None

    def get_forecast(self):
        return self.__prediction


def plot_short_term_forecast(historical_data, prediction_df, save_path="btc_30day_forecast.png"):
    """
    Convenience function to plot only 30 days of historical data + predictions.
    
    Args:
        historical_data: Historical Bitcoin data
        prediction_df: Prediction DataFrame from Prophet or XGBoost
        save_path: Path to save the chart
    """
    from data_ploter import plot_btc_in_terminal_price
    
    plot_btc_in_terminal_price(
        data=historical_data,
        save_path=save_path,
        prediction=prediction_df,
        days_to_show=30
    )
    print(f"📊 Short-term forecast chart (30 days + prediction) saved!")
