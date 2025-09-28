from predictors.predictor_test import PredictorTest
from sklearn.model_selection import TimeSeriesSplit

import pandas as pd
from xgboost import XGBRegressor
import numpy as np


class XgBoostPredictor(PredictorTest):
    def __init__(
        self, dataset_in_days: pd.DataFrame, remove_last_30_days: bool = False
    ):
        self.__remove_last_30_days = remove_last_30_days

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

        # Feature engineering más sofisticado para datos históricos largos
        # Lag features - más conservador para estabilidad
        for lag in [1, 2, 3, 7, 14, 30]:  # Lags más estratégicos
            closet_dataset[f"lag_{lag}"] = closet_dataset["y"].shift(lag)
        
        # Rolling statistics con ventanas más relevantes para Bitcoin
        for window in [7, 14, 30, 90]:
            closet_dataset[f"rolling_mean_{window}"] = closet_dataset["y"].rolling(window=window).mean()
            closet_dataset[f"rolling_std_{window}"] = closet_dataset["y"].rolling(window=window).std()
            closet_dataset[f"rolling_min_{window}"] = closet_dataset["y"].rolling(window=window).min()
            closet_dataset[f"rolling_max_{window}"] = closet_dataset["y"].rolling(window=window).max()
        
        # Price change features
        for period in [1, 7, 30]:
            closet_dataset[f"price_change_{period}d"] = closet_dataset["y"].pct_change(period)
        
        # Volatility features
        closet_dataset["volatility_7d"] = closet_dataset["y"].rolling(7).std() / closet_dataset["y"].rolling(7).mean()
        closet_dataset["volatility_30d"] = closet_dataset["y"].rolling(30).std() / closet_dataset["y"].rolling(30).mean()
        
        # Technical indicators
        closet_dataset["rsi_14"] = self._calculate_rsi(closet_dataset["y"], 14)
        closet_dataset["sma_20"] = closet_dataset["y"].rolling(20).mean()
        closet_dataset["ema_12"] = closet_dataset["y"].ewm(span=12).mean()
        closet_dataset["ema_26"] = closet_dataset["y"].ewm(span=26).mean()
        closet_dataset["macd"] = closet_dataset["ema_12"] - closet_dataset["ema_26"]
        
        # Bollinger Bands
        sma_20 = closet_dataset["y"].rolling(20).mean()
        std_20 = closet_dataset["y"].rolling(20).std()
        closet_dataset["bb_upper"] = sma_20 + (2 * std_20)
        closet_dataset["bb_lower"] = sma_20 - (2 * std_20)
        closet_dataset["bb_position"] = (closet_dataset["y"] - closet_dataset["bb_lower"]) / (closet_dataset["bb_upper"] - closet_dataset["bb_lower"])
        
        # Trend features
        closet_dataset["trend_7d"] = closet_dataset["y"] / closet_dataset["y"].shift(7) - 1
        closet_dataset["trend_30d"] = closet_dataset["y"] / closet_dataset["y"].shift(30) - 1
        
        # Momentum features
        closet_dataset["momentum_14"] = closet_dataset["y"] - closet_dataset["y"].shift(14)
        
        # Drop rows with NaN values created by feature engineering
        closet_dataset = closet_dataset.dropna().reset_index(drop=True)

        # Define features and target variable
        feature_cols = [col for col in closet_dataset.columns if col not in ["ds", "y"]]
        X = closet_dataset[feature_cols]
        y = closet_dataset["y"]

        # Modelo optimizado para series temporales financieras con muchos datos
        model = XGBRegressor(
            objective="reg:squarederror", 
            n_estimators=1000,    # Más árboles para aprovechar datos históricos
            max_depth=6,          # Reducido para evitar overfitting
            learning_rate=0.03,   # Más bajo para aprendizaje gradual
            subsample=0.85,       # Sampling para robustez
            colsample_bytree=0.85,
            colsample_bylevel=0.85,
            random_state=42,
            reg_alpha=0.05,       # L1 regularization reducida
            reg_lambda=0.05,      # L2 regularization reducida
            min_child_weight=3,   # Evita splits en nodos pequeños
            gamma=0.1,            # Regularización adicional
            n_jobs=-1             # Usar todos los cores
        )

        # Time series cross-validation - use the full dataset for training
        # Split data: use 80% for training, 20% for final validation
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Fit the model
        model.fit(X_train, y_train)

        # Estrategia de predicción más conservadora y realista
        predictions = []
        
        # Obtener datos recientes para baseline
        recent_data = closet_dataset.tail(30).copy()
        current_price = recent_data["y"].iloc[-1]
        recent_volatility = recent_data["y"].pct_change().std()
        
        # Calcular tendencia reciente más suave
        short_trend = (recent_data["y"].iloc[-1] - recent_data["y"].iloc[-7]) / 7
        medium_trend = (recent_data["y"].iloc[-1] - recent_data["y"].iloc[-14]) / 14
        
        # Promedio ponderado de tendencias para suavizar
        trend = 0.6 * short_trend + 0.4 * medium_trend
        
        # Usar predicción del modelo solo para el primer día, luego usar tendencia suavizada
        for i in range(15):
            if i == 0:
                # Primera predicción usa el modelo
                last_features = closet_dataset[feature_cols].iloc[-1:].copy()
                model_pred = model.predict(last_features)[0]
                
                # Combinar predicción del modelo con precio actual para suavizar
                next_pred = 0.7 * current_price + 0.3 * model_pred
            else:
                # Predicciones siguientes usan tendencia suavizada
                # Aplicar tendencia con decaimiento para evitar divergencia
                trend_decay = 0.95 ** i  # Decaimiento exponencial
                next_pred = predictions[-1] + (trend * trend_decay)
                
                # Agregar ruido controlado basado en volatilidad histórica
                noise = np.random.normal(0, recent_volatility * current_price * 0.005)
                next_pred += noise
                
                # Limitar cambios extremos día a día (máximo 5%)
                max_change = predictions[-1] * 0.05
                if abs(next_pred - predictions[-1]) > max_change:
                    if next_pred > predictions[-1]:
                        next_pred = predictions[-1] + max_change
                    else:
                        next_pred = predictions[-1] - max_change
            
            predictions.append(next_pred)


        # Create a DataFrame for predictions
        future_dates = pd.date_range(
            start=closet_dataset["ds"].iloc[-1] + pd.Timedelta(days=1), periods=15
        )
        prediction_df = pd.DataFrame({"date": future_dates, "close": predictions})

        return prediction_df

    def _calculate_rsi(self, prices, period=14):
        """Calculate Relative Strength Index (RSI)"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def get_forecast(self):
        return self.__prediction
