from infrastructure.api import FMP
from data_ploter import plot_btc_in_terminal_price
from predictors import ProphetPredictor
from predictors import XgBoostPredictor
import pandas as pd


def read_api_key() -> str:
    """
    Read the API key from api_key.md file.

    Returns:
        str: The API key value
    """
    try:
        with open("api_key.md", "r") as file:
            content = file.read().strip()
            # Extract the key value after "KEY="
            if content.startswith("KEY="):
                return content.split("KEY=", 1)[1]
            else:
                raise ValueError(
                    "Invalid format in api_key.md. Expected format: KEY=<your_key>"
                )
    except FileNotFoundError:
        raise FileNotFoundError("api_key.md file not found")
    except Exception as e:
        raise Exception(f"Error reading API key: {str(e)}")


def main():
    fmp = FMP(read_api_key())

    # Fetch BTC price data
    btc_data = fmp.read_btc_price_close_eur_time_period_1_hour()

    

    # loading this data in a pandas dataframe
    btc_data_in_day_time_series = pd.DataFrame(btc_data)


    
    prophet = ProphetPredictor(btc_data_in_day_time_series, True)
    xgboost = XgBoostPredictor(btc_data_in_day_time_series, True)

    # Accessing the forecast and MAE
    mae_prophet = prophet.mae
    mae_xgboost = xgboost.mae 

    if mae_prophet < mae_xgboost:
        print(f"Using Prophet model with MAE: {mae_prophet:.2f}")
        forecast = ProphetPredictor(btc_data_in_day_time_series).get_forecast()
    else:
        print(f"Using XGBoost model with MAE: {mae_xgboost:.2f}")
        forecast = XgBoostPredictor(btc_data_in_day_time_series).get_forecast()

    # Plot the data in terminal
    plot_btc_in_terminal_price(btc_data, prediction=forecast)

    plot_btc_in_terminal_price(btc_data, save_path="btc_price_chart_prophet.png", prediction=ProphetPredictor(btc_data_in_day_time_series).get_forecast(), days_to_show=30)

    plot_btc_in_terminal_price(btc_data, save_path="btc_price_chart_xgboost.png", prediction=XgBoostPredictor(btc_data_in_day_time_series).get_forecast(), days_to_show=30)


if __name__ == "__main__":
    main()
