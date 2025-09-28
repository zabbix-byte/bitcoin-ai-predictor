# Bitcoin Price Analyzer 🚀

A comprehensive Bitcoin price analysis and prediction system using machine learning models with 5 years of historical data.

## 📊 Features

- **Historical Data Analysis**: Displays up to 6 months of Bitcoin price data
- **Multiple Prediction Models**: Prophet and XGBoost for 15-day forecasts  
- **Interactive Charts**: Terminal and high-quality PNG chart generation
- **Real-time Data**: Fetches live Bitcoin data from financial APIs
- **Price Labels**: Shows exact prices on every chart point
- **Focused Views**: 30-day historical + 15-day prediction charts

## 🔧 Setup Instructions

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd btc_analiser
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

Required packages:
- `pandas`
- `numpy` 
- `matplotlib`
- `plotext`
- `prophet`
- `xgboost`
- `scikit-learn`
- `requests`

### 3. API Key Configuration 🔑

This project requires financial data API access. Follow these steps:

#### Option 1: Financial Modeling Prep (Recommended)
1. **Go to**: [https://financialmodelingprep.com/developer/docs](https://financialmodelingprep.com/developer/docs)
2. **Sign up** for a free account
3. **Get your API key** from the dashboard
4. **Free tier includes**: 250 requests/day (sufficient for testing)

#### Option 2: Alpha Vantage
1. **Go to**: [https://www.alphavantage.co/support/#api-key](https://www.alphavantage.co/support/#api-key)
2. **Sign up** for a free account
3. **Get your API key** immediately
4. **Free tier includes**: 5 API requests/minute, 500 requests/day

#### Option 3: Twelve Data
1. **Go to**: [https://twelvedata.com/pricing](https://twelvedata.com/pricing)
2. **Sign up** for free account
3. **Get API key** from dashboard
4. **Free tier includes**: 800 requests/day

### 4. Add Your API Key

Create or edit the `api_key.md` file in the project root:

```markdown
# API Configuration

## Financial Modeling Prep
API_KEY = "your_api_key_here"
```

**⚠️ Important Security Notes:**
- Never commit your actual API key to version control
- The `api_key.md` file is already in `.gitignore`
- Keep your API key private and secure

### 5. Test the Setup

Run the test script to verify everything works:
```bash
python test_plotter.py
```

## 🚀 Usage

### Basic Usage
```python
from predictors.prophet import ProphetPredictor
from predictors.xgboost_p import XgBoostPredictor
from data_ploter import plot_btc_in_terminal_price

# Load your Bitcoin data
bitcoin_data = load_bitcoin_data()  # Your data loading function

# Generate predictions
prophet_predictor = ProphetPredictor(bitcoin_data)
prediction = prophet_predictor.get_forecast()

# Create 30-day focused chart
plot_btc_in_terminal_price(
    data=bitcoin_data,
    save_path="bitcoin_forecast.png", 
    prediction=prediction,
    days_to_show=30  # Shows last 30 days + 15 day forecast
)
```

### Advanced Configuration
```python
# Prophet with daily seasonality
prophet_predictor = ProphetPredictor(
    dataset_in_days=bitcoin_data,
    use_daily_seasonality=True  # Enable for intraday patterns
)

# XGBoost predictor
xgboost_predictor = XgBoostPredictor(
    dataset_in_days=bitcoin_data,
    remove_last_30_days=False  # Use all available data
)
```

## 📈 Chart Options

### Display Timeframes
- **30 days**: `days_to_show=30` (default, focused view)
- **3 months**: `days_to_show=90`
- **6 months**: `days_to_show=180`

### Chart Features
- **Price Labels**: Every data point shows exact price
- **Color Coding**: Blue for historical, orange for predictions
- **High/Low Lines**: Shows daily trading ranges
- **Statistics Box**: Min, max, current, and predicted prices

## 🔍 API Rate Limits & Best Practices

### Rate Limit Management
```python
import time

# Add delays between API calls
time.sleep(1)  # 1 second between requests

# Batch requests when possible
# Cache data locally to reduce API calls
```

### When to Use API Keys

**Real-time Analysis**:
- Fetching current Bitcoin prices
- Getting latest market data
- Live trading analysis

**Historical Data Updates**:
- Weekly data refresh
- Backtesting new models
- Updating training datasets

**Production Deployment**:
- Automated daily predictions
- Real-time price monitoring
- Alert systems

### API Key Rotation
For production systems:
1. Use multiple API keys
2. Implement key rotation
3. Monitor usage limits
4. Set up fallback APIs

## 🛡️ Security Best Practices

1. **Environment Variables**: Store API keys in environment variables
   ```bash
   export BTC_API_KEY="your_key_here"
   ```

2. **Configuration Files**: Use separate config files (not committed to git)
   ```python
   # config_local.py (in .gitignore)
   API_KEY = "your_actual_key"
   ```

3. **Docker Secrets**: For containerized deployments
4. **Cloud Key Management**: Use AWS Secrets Manager, Azure Key Vault, etc.

## 📋 Project Structure

```
btc_analiser/
├── README.md                 # This file
├── api_key.md               # Your API configuration (not committed)
├── .gitignore               # Git ignore rules
├── main.py                  # Main application
├── data_ploter.py          # Chart generation
├── infrastructure/
│   └── api.py              # API data fetching
├── predictors/
│   ├── prophet.py          # Prophet model
│   ├── xgboost_p.py        # XGBoost model
│   └── predictor_test.py   # Model testing
└── test_plotter.py         # Test script
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add your API key to `api_key.md` (local only)
4. Test your changes
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

This project is for educational and research purposes. Please ensure compliance with API terms of service.

## 🆘 Troubleshooting

### Common Issues

**"API Key Error"**:
- Check your `api_key.md` file exists and has correct format
- Verify your API key is valid and active
- Ensure you haven't exceeded rate limits

**"No Data Returned"**:
- Check your internet connection
- Verify API endpoints are correct
- Try a different API provider

**"Import Errors"**:
- Install all required packages: `pip install -r requirements.txt`
- Check Python version compatibility (3.7+)

### Getting Help
1. Check API provider documentation
2. Verify rate limits and quotas
3. Test with sample API calls
4. Review error logs and messages

---

**Happy Bitcoin Analysis! 📈🚀**