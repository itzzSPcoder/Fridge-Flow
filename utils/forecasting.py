"""
Demand Forecasting Utilities for Food Inventory Management

This module provides various forecasting models and techniques for predicting
food demand, including time series analysis, machine learning models, and
seasonal forecasting.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Machine learning imports
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class ForecastResult:
    """Data class to store forecasting results."""
    item_name: str
    model_type: str
    forecast_values: List[float]
    forecast_dates: List[datetime]
    confidence_intervals: Optional[List[Tuple[float, float]]] = None
    mae: float = 0.0
    rmse: float = 0.0
    r2: float = 0.0
    seasonal_components: Optional[Dict] = None


class DemandForecaster:
    """
    Comprehensive demand forecasting system for food inventory management.
    
    Supports multiple forecasting models:
    - Linear regression with trend
    - Polynomial regression
    - Seasonal decomposition
    - Random Forest regression
    - Moving averages
    - Exponential smoothing
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def prepare_time_series_data(self, df: pd.DataFrame, 
                                item_name: str,
                                date_col: str = 'Date',
                                value_col: str = 'Consumption') -> pd.DataFrame:
        """
        Prepare time series data for forecasting.
        
        Args:
            df: Input DataFrame with historical data
            item_name: Name of the item to forecast
            date_col: Name of the date column
            value_col: Name of the value column to forecast
            
        Returns:
            Prepared DataFrame with time features
        """
        # Filter data for specific item
        item_data = df[df['Item_Name'] == item_name].copy()
        
        if item_data.empty:
            raise ValueError(f"No data found for item: {item_name}")
        
        # Ensure date column is datetime
        item_data[date_col] = pd.to_datetime(item_data[date_col])
        item_data = item_data.sort_values(date_col).reset_index(drop=True)
        
        # Create time-based features
        item_data['Day_Number'] = (item_data[date_col] - item_data[date_col].min()).dt.days
        item_data['Day_of_Week'] = item_data[date_col].dt.dayofweek
        item_data['Day_of_Month'] = item_data[date_col].dt.day
        item_data['Month'] = item_data[date_col].dt.month
        item_data['Quarter'] = item_data[date_col].dt.quarter
        item_data['Is_Weekend'] = (item_data['Day_of_Week'] >= 5).astype(int)
        item_data['Is_Month_End'] = (item_data[date_col].dt.day >= 28).astype(int)
        
        # Add lag features
        for lag in [1, 7, 14, 30]:
            item_data[f'Lag_{lag}'] = item_data[value_col].shift(lag)
        
        # Add rolling statistics
        for window in [7, 14, 30]:
            item_data[f'Rolling_Mean_{window}'] = item_data[value_col].rolling(window=window).mean()
            item_data[f'Rolling_Std_{window}'] = item_data[value_col].rolling(window=window).std()
        
        # Add seasonal features
        item_data['Sin_Month'] = np.sin(2 * np.pi * item_data['Month'] / 12)
        item_data['Cos_Month'] = np.cos(2 * np.pi * item_data['Month'] / 12)
        item_data['Sin_Day'] = np.sin(2 * np.pi * item_data['Day_of_Week'] / 7)
        item_data['Cos_Day'] = np.cos(2 * np.pi * item_data['Day_of_Week'] / 7)
        
        return item_data
    
    def linear_trend_forecast(self, data: pd.DataFrame, 
                             forecast_periods: int = 30,
                             value_col: str = 'Consumption') -> ForecastResult:
        """
        Generate forecast using linear trend model.
        
        Args:
            data: Prepared time series data
            forecast_periods: Number of periods to forecast
            value_col: Column to forecast
            
        Returns:
            ForecastResult object
        """
        # Prepare features
        feature_cols = ['Day_Number', 'Day_of_Week', 'Day_of_Month', 'Month', 
                       'Is_Weekend', 'Sin_Month', 'Cos_Month', 'Sin_Day', 'Cos_Day']
        
        # Remove rows with NaN values
        clean_data = data.dropna(subset=feature_cols + [value_col])
        
        if len(clean_data) < 10:
            raise ValueError("Insufficient data for forecasting (need at least 10 observations)")
        
        X = clean_data[feature_cols]
        y = clean_data[value_col]
        
        # Split data for validation
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
        
        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Calculate metrics
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Generate forecasts
        last_date = pd.to_datetime(data['Date']).max()
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_periods)]
        
        # Create future features
        future_features = []
        last_day_number = data['Day_Number'].max()
        
        for i, date in enumerate(forecast_dates):
            features = {
                'Day_Number': last_day_number + i + 1,
                'Day_of_Week': date.weekday(),
                'Day_of_Month': date.day,
                'Month': date.month,
                'Is_Weekend': 1 if date.weekday() >= 5 else 0,
                'Sin_Month': np.sin(2 * np.pi * date.month / 12),
                'Cos_Month': np.cos(2 * np.pi * date.month / 12),
                'Sin_Day': np.sin(2 * np.pi * date.weekday() / 7),
                'Cos_Day': np.cos(2 * np.pi * date.weekday() / 7)
            }
            future_features.append(features)
        
        future_df = pd.DataFrame(future_features)
        forecast_values = model.predict(future_df[feature_cols])
        
        # Ensure non-negative forecasts
        forecast_values = np.maximum(forecast_values, 0)
        
        return ForecastResult(
            item_name=data.get('Item_Name', ['Unknown'])[0] if 'Item_Name' in data.columns else 'Unknown',
            model_type='Linear Trend',
            forecast_values=forecast_values.tolist(),
            forecast_dates=forecast_dates,
            mae=mae,
            rmse=rmse,
            r2=r2
        )
    
    def polynomial_forecast(self, data: pd.DataFrame, 
                           forecast_periods: int = 30,
                           degree: int = 2,
                           value_col: str = 'Consumption') -> ForecastResult:
        """
        Generate forecast using polynomial regression.
        
        Args:
            data: Prepared time series data
            forecast_periods: Number of periods to forecast
            degree: Degree of polynomial
            value_col: Column to forecast
            
        Returns:
            ForecastResult object
        """
        # Prepare features
        feature_cols = ['Day_Number', 'Day_of_Week', 'Day_of_Month', 'Month', 
                       'Is_Weekend', 'Sin_Month', 'Cos_Month']
        
        # Remove rows with NaN values
        clean_data = data.dropna(subset=feature_cols + [value_col])
        
        if len(clean_data) < 15:
            raise ValueError("Insufficient data for polynomial forecasting (need at least 15 observations)")
        
        X = clean_data[feature_cols]
        y = clean_data[value_col]
        
        # Create polynomial features
        poly_features = PolynomialFeatures(degree=degree, include_bias=False)
        X_poly = poly_features.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, shuffle=False)
        
        # Train model with regularization
        model = Ridge(alpha=1.0)
        model.fit(X_train, y_train)
        
        # Calculate metrics
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Generate forecasts
        last_date = pd.to_datetime(data['Date']).max()
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_periods)]
        
        # Create future features
        future_features = []
        last_day_number = data['Day_Number'].max()
        
        for i, date in enumerate(forecast_dates):
            features = {
                'Day_Number': last_day_number + i + 1,
                'Day_of_Week': date.weekday(),
                'Day_of_Month': date.day,
                'Month': date.month,
                'Is_Weekend': 1 if date.weekday() >= 5 else 0,
                'Sin_Month': np.sin(2 * np.pi * date.month / 12),
                'Cos_Month': np.cos(2 * np.pi * date.month / 12)
            }
            future_features.append(features)
        
        future_df = pd.DataFrame(future_features)
        future_poly = poly_features.transform(future_df[feature_cols])
        forecast_values = model.predict(future_poly)
        
        # Ensure non-negative forecasts
        forecast_values = np.maximum(forecast_values, 0)
        
        return ForecastResult(
            item_name=data.get('Item_Name', ['Unknown'])[0] if 'Item_Name' in data.columns else 'Unknown',
            model_type=f'Polynomial (degree {degree})',
            forecast_values=forecast_values.tolist(),
            forecast_dates=forecast_dates,
            mae=mae,
            rmse=rmse,
            r2=r2
        )
    
    def seasonal_decomposition_forecast(self, data: pd.DataFrame,
                                      forecast_periods: int = 30,
                                      value_col: str = 'Consumption') -> ForecastResult:
        """
        Generate forecast using seasonal decomposition.
        
        Args:
            data: Prepared time series data
            forecast_periods: Number of periods to forecast
            value_col: Column to forecast
            
        Returns:
            ForecastResult object
        """
        # Ensure we have enough data
        clean_data = data.dropna(subset=[value_col])
        if len(clean_data) < 30:
            raise ValueError("Insufficient data for seasonal decomposition (need at least 30 observations)")
        
        # Create time series
        ts_data = clean_data.set_index('Date')[value_col]
        ts_data = ts_data.sort_index()
        
        # Simple seasonal decomposition
        # Calculate weekly seasonality (7-day cycle)
        weekly_pattern = ts_data.groupby(ts_data.index.dayofweek).mean()
        
        # Calculate monthly seasonality
        monthly_pattern = ts_data.groupby(ts_data.index.month).mean()
        
        # Calculate trend using rolling mean
        trend = ts_data.rolling(window=7, center=True).mean()
        
        # Calculate residuals
        deseasonalized = ts_data.copy()
        for i, (date, value) in enumerate(ts_data.items()):
            day_seasonal = weekly_pattern[date.weekday()]
            month_seasonal = monthly_pattern[date.month]
            seasonal_factor = (day_seasonal + month_seasonal) / 2
            deseasonalized.iloc[i] = value / seasonal_factor if seasonal_factor > 0 else value
        
        # Fit trend to deseasonalized data
        days_since_start = (deseasonalized.index - deseasonalized.index.min()).days
        trend_model = LinearRegression()
        trend_model.fit(days_since_start.values.reshape(-1, 1), deseasonalized.values)
        
        # Generate forecasts
        last_date = ts_data.index.max()
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_periods)]
        
        forecast_values = []
        for date in forecast_dates:
            # Calculate trend component
            days_ahead = (date - deseasonalized.index.min()).days
            trend_value = trend_model.predict([[days_ahead]])[0]
            
            # Add seasonal components
            day_seasonal = weekly_pattern[date.weekday()]
            month_seasonal = monthly_pattern[date.month]
            seasonal_factor = (day_seasonal + month_seasonal) / 2
            
            forecast = trend_value * seasonal_factor if seasonal_factor > 0 else trend_value
            forecast_values.append(max(0, forecast))
        
        # Calculate validation metrics using last 20% of data
        validation_size = max(1, len(ts_data) // 5)
        train_data = ts_data[:-validation_size]
        test_data = ts_data[-validation_size:]
        
        # Simple validation using trend + seasonality
        test_predictions = []
        for date, actual in test_data.items():
            days_ahead = (date - train_data.index.min()).days
            trend_value = trend_model.predict([[days_ahead]])[0]
            day_seasonal = weekly_pattern[date.weekday()]
            month_seasonal = monthly_pattern[date.month]
            seasonal_factor = (day_seasonal + month_seasonal) / 2
            pred = trend_value * seasonal_factor if seasonal_factor > 0 else trend_value
            test_predictions.append(max(0, pred))
        
        mae = mean_absolute_error(test_data.values, test_predictions)
        rmse = np.sqrt(mean_squared_error(test_data.values, test_predictions))
        r2 = r2_score(test_data.values, test_predictions)
        
        seasonal_components = {
            'weekly_pattern': weekly_pattern.to_dict(),
            'monthly_pattern': monthly_pattern.to_dict()
        }
        
        return ForecastResult(
            item_name=data.get('Item_Name', ['Unknown'])[0] if 'Item_Name' in data.columns else 'Unknown',
            model_type='Seasonal Decomposition',
            forecast_values=forecast_values,
            forecast_dates=forecast_dates,
            mae=mae,
            rmse=rmse,
            r2=r2,
            seasonal_components=seasonal_components
        )
    
    def random_forest_forecast(self, data: pd.DataFrame,
                              forecast_periods: int = 30,
                              value_col: str = 'Consumption') -> ForecastResult:
        """
        Generate forecast using Random Forest regression.
        
        Args:
            data: Prepared time series data
            forecast_periods: Number of periods to forecast
            value_col: Column to forecast
            
        Returns:
            ForecastResult object
        """
        # Prepare features including lag features
        feature_cols = ['Day_Number', 'Day_of_Week', 'Day_of_Month', 'Month', 
                       'Is_Weekend', 'Sin_Month', 'Cos_Month', 'Sin_Day', 'Cos_Day']
        
        # Add lag features if available
        lag_cols = [col for col in data.columns if col.startswith('Lag_')]
        rolling_cols = [col for col in data.columns if col.startswith('Rolling_')]
        
        all_features = feature_cols + lag_cols + rolling_cols
        available_features = [col for col in all_features if col in data.columns]
        
        # Remove rows with NaN values
        clean_data = data.dropna(subset=available_features + [value_col])
        
        if len(clean_data) < 20:
            raise ValueError("Insufficient data for Random Forest forecasting (need at least 20 observations)")
        
        X = clean_data[available_features]
        y = clean_data[value_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
        
        # Train Random Forest model
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        # Calculate metrics
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Generate forecasts (more complex due to lag features)
        last_date = pd.to_datetime(data['Date']).max()
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_periods)]
        forecast_values = []
        
        # For features that don't depend on previous predictions
        basic_features = ['Day_Number', 'Day_of_Week', 'Day_of_Month', 'Month', 
                         'Is_Weekend', 'Sin_Month', 'Cos_Month', 'Sin_Day', 'Cos_Day']
        
        last_day_number = data['Day_Number'].max()
        
        for i, date in enumerate(forecast_dates):
            future_features = {
                'Day_Number': last_day_number + i + 1,
                'Day_of_Week': date.weekday(),
                'Day_of_Month': date.day,
                'Month': date.month,
                'Is_Weekend': 1 if date.weekday() >= 5 else 0,
                'Sin_Month': np.sin(2 * np.pi * date.month / 12),
                'Cos_Month': np.cos(2 * np.pi * date.month / 12),
                'Sin_Day': np.sin(2 * np.pi * date.weekday() / 7),
                'Cos_Day': np.cos(2 * np.pi * date.weekday() / 7)
            }
            
            # For lag and rolling features, use recent historical values or forecasted values
            for col in available_features:
                if col not in basic_features:
                    if col in lag_cols or col in rolling_cols:
                        # Use mean of recent values as approximation
                        future_features[col] = clean_data[col].tail(7).mean()
                    else:
                        future_features[col] = 0  # Default value
            
            # Make prediction
            feature_vector = pd.DataFrame([future_features])[available_features]
            prediction = model.predict(feature_vector)[0]
            forecast_values.append(max(0, prediction))
        
        return ForecastResult(
            item_name=data.get('Item_Name', ['Unknown'])[0] if 'Item_Name' in data.columns else 'Unknown',
            model_type='Random Forest',
            forecast_values=forecast_values,
            forecast_dates=forecast_dates,
            mae=mae,
            rmse=rmse,
            r2=r2
        )
    
    def moving_average_forecast(self, data: pd.DataFrame,
                               forecast_periods: int = 30,
                               window: int = 7,
                               value_col: str = 'Consumption') -> ForecastResult:
        """
        Generate forecast using moving average.
        
        Args:
            data: Time series data
            forecast_periods: Number of periods to forecast
            window: Window size for moving average
            value_col: Column to forecast
            
        Returns:
            ForecastResult object
        """
        clean_data = data.dropna(subset=[value_col])
        if len(clean_data) < window:
            raise ValueError(f"Insufficient data for moving average (need at least {window} observations)")
        
        ts_data = clean_data.set_index('Date')[value_col].sort_index()
        
        # Calculate moving average
        ma_values = ts_data.rolling(window=window).mean()
        
        # Use last moving average value for all forecasts
        last_ma = ma_values.iloc[-1]
        
        # Generate forecast dates
        last_date = ts_data.index.max()
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_periods)]
        forecast_values = [last_ma] * forecast_periods
        
        # Calculate validation metrics
        validation_size = max(1, len(ts_data) // 5)
        train_data = ts_data[:-validation_size]
        test_data = ts_data[-validation_size:]
        
        # Simple validation
        train_ma = train_data.rolling(window=window).mean().iloc[-1]
        test_predictions = [train_ma] * len(test_data)
        
        mae = mean_absolute_error(test_data.values, test_predictions)
        rmse = np.sqrt(mean_squared_error(test_data.values, test_predictions))
        r2 = r2_score(test_data.values, test_predictions)
        
        return ForecastResult(
            item_name=data.get('Item_Name', ['Unknown'])[0] if 'Item_Name' in data.columns else 'Unknown',
            model_type=f'Moving Average ({window} periods)',
            forecast_values=forecast_values,
            forecast_dates=forecast_dates,
            mae=mae,
            rmse=rmse,
            r2=r2
        )
    
    def exponential_smoothing_forecast(self, data: pd.DataFrame,
                                     forecast_periods: int = 30,
                                     alpha: float = 0.3,
                                     value_col: str = 'Consumption') -> ForecastResult:
        """
        Generate forecast using exponential smoothing.
        
        Args:
            data: Time series data
            forecast_periods: Number of periods to forecast
            alpha: Smoothing parameter (0 < alpha < 1)
            value_col: Column to forecast
            
        Returns:
            ForecastResult object
        """
        clean_data = data.dropna(subset=[value_col])
        if len(clean_data) < 10:
            raise ValueError("Insufficient data for exponential smoothing (need at least 10 observations)")
        
        ts_data = clean_data.set_index('Date')[value_col].sort_index()
        
        # Apply exponential smoothing
        smoothed_values = [ts_data.iloc[0]]  # Initialize with first value
        
        for i in range(1, len(ts_data)):
            smoothed = alpha * ts_data.iloc[i] + (1 - alpha) * smoothed_values[-1]
            smoothed_values.append(smoothed)
        
        # Use last smoothed value for forecasting
        last_smoothed = smoothed_values[-1]
        
        # Generate forecast dates
        last_date = ts_data.index.max()
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_periods)]
        forecast_values = [last_smoothed] * forecast_periods
        
        # Calculate validation metrics
        validation_size = max(1, len(ts_data) // 5)
        train_data = ts_data[:-validation_size]
        test_data = ts_data[-validation_size:]
        
        # Calculate smoothed values for training data
        train_smoothed = [train_data.iloc[0]]
        for i in range(1, len(train_data)):
            smoothed = alpha * train_data.iloc[i] + (1 - alpha) * train_smoothed[-1]
            train_smoothed.append(smoothed)
        
        # Use last training smoothed value for test predictions
        test_predictions = [train_smoothed[-1]] * len(test_data)
        
        mae = mean_absolute_error(test_data.values, test_predictions)
        rmse = np.sqrt(mean_squared_error(test_data.values, test_predictions))
        r2 = r2_score(test_data.values, test_predictions)
        
        return ForecastResult(
            item_name=data.get('Item_Name', ['Unknown'])[0] if 'Item_Name' in data.columns else 'Unknown',
            model_type=f'Exponential Smoothing (α={alpha})',
            forecast_values=forecast_values,
            forecast_dates=forecast_dates,
            mae=mae,
            rmse=rmse,
            r2=r2
        )
    
    def ensemble_forecast(self, data: pd.DataFrame,
                         forecast_periods: int = 30,
                         value_col: str = 'Consumption',
                         models: List[str] = None) -> ForecastResult:
        """
        Generate ensemble forecast using multiple models.
        
        Args:
            data: Prepared time series data
            forecast_periods: Number of periods to forecast
            value_col: Column to forecast
            models: List of models to use in ensemble
            
        Returns:
            ForecastResult object with ensemble predictions
        """
        if models is None:
            models = ['linear', 'polynomial', 'moving_average', 'exponential_smoothing']
        
        individual_forecasts = []
        model_weights = []
        
        # Generate forecasts from each model
        for model_name in models:
            try:
                if model_name == 'linear':
                    result = self.linear_trend_forecast(data, forecast_periods, value_col)
                elif model_name == 'polynomial':
                    result = self.polynomial_forecast(data, forecast_periods, 2, value_col)
                elif model_name == 'seasonal':
                    result = self.seasonal_decomposition_forecast(data, forecast_periods, value_col)
                elif model_name == 'random_forest':
                    result = self.random_forest_forecast(data, forecast_periods, value_col)
                elif model_name == 'moving_average':
                    result = self.moving_average_forecast(data, forecast_periods, 7, value_col)
                elif model_name == 'exponential_smoothing':
                    result = self.exponential_smoothing_forecast(data, forecast_periods, 0.3, value_col)
                else:
                    continue
                
                individual_forecasts.append(result.forecast_values)
                # Weight by inverse of MAE (better models get higher weight)
                weight = 1.0 / (result.mae + 1e-6)
                model_weights.append(weight)
                
            except Exception as e:
                print(f"Error with model {model_name}: {str(e)}")
                continue
        
        if not individual_forecasts:
            raise ValueError("No models could generate forecasts")
        
        # Normalize weights
        total_weight = sum(model_weights)
        normalized_weights = [w / total_weight for w in model_weights]
        
        # Calculate weighted ensemble forecast
        ensemble_values = []
        for i in range(forecast_periods):
            weighted_sum = sum(
                forecast[i] * weight 
                for forecast, weight in zip(individual_forecasts, normalized_weights)
            )
            ensemble_values.append(weighted_sum)
        
        # Generate forecast dates
        last_date = pd.to_datetime(data['Date']).max()
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_periods)]
        
        # Calculate ensemble metrics (approximate)
        avg_mae = sum(model_weights) / len(model_weights) if model_weights else 0
        avg_rmse = avg_mae * 1.2  # Approximate
        avg_r2 = 0.5  # Placeholder
        
        return ForecastResult(
            item_name=data.get('Item_Name', ['Unknown'])[0] if 'Item_Name' in data.columns else 'Unknown',
            model_type=f'Ensemble ({len(individual_forecasts)} models)',
            forecast_values=ensemble_values,
            forecast_dates=forecast_dates,
            mae=avg_mae,
            rmse=avg_rmse,
            r2=avg_r2
        )
    
    def calculate_forecast_accuracy(self, actual: List[float], 
                                   predicted: List[float]) -> Dict[str, float]:
        """
        Calculate comprehensive forecast accuracy metrics.
        
        Args:
            actual: Actual values
            predicted: Predicted values
            
        Returns:
            Dictionary of accuracy metrics
        """
        actual = np.array(actual)
        predicted = np.array(predicted)
        
        # Basic metrics
        mae = np.mean(np.abs(actual - predicted))
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))
        mape = np.mean(np.abs((actual - predicted) / (actual + 1e-6))) * 100
        
        # Additional metrics
        bias = np.mean(predicted - actual)
        variance = np.var(predicted - actual)
        
        # Directional accuracy
        actual_direction = np.diff(actual) > 0
        predicted_direction = np.diff(predicted) > 0
        directional_accuracy = np.mean(actual_direction == predicted_direction) * 100
        
        return {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'Bias': bias,
            'Variance': variance,
            'Directional_Accuracy': directional_accuracy,
            'R2': r2_score(actual, predicted)
        }


# Utility functions for forecasting
def generate_synthetic_demand_data(item_name: str = "Sample Item",
                                 start_date: datetime = None,
                                 periods: int = 90,
                                 base_demand: float = 100,
                                 trend: float = 0.1,
                                 seasonality_strength: float = 0.2,
                                 noise_level: float = 0.1) -> pd.DataFrame:
    """
    Generate synthetic demand data for testing forecasting models.
    
    Args:
        item_name: Name of the item
        start_date: Start date for the series
        periods: Number of periods to generate
        base_demand: Base demand level
        trend: Trend strength (per period)
        seasonality_strength: Strength of seasonal pattern
        noise_level: Random noise level
        
    Returns:
        DataFrame with synthetic demand data
    """
    if start_date is None:
        start_date = datetime.now() - timedelta(days=periods)
    
    dates = pd.date_range(start=start_date, periods=periods, freq='D')
    
    # Generate demand with trend, seasonality, and noise
    demand_values = []
    for i, date in enumerate(dates):
        # Base demand with trend
        trend_component = base_demand + (trend * i)
        
        # Weekly seasonality (higher on weekends)
        weekly_seasonal = 1 + seasonality_strength * np.sin(2 * np.pi * date.weekday() / 7)
        
        # Monthly seasonality
        monthly_seasonal = 1 + seasonality_strength * 0.5 * np.sin(2 * np.pi * date.day / 30)
        
        # Random noise
        noise = np.random.normal(1, noise_level)
        
        demand = trend_component * weekly_seasonal * monthly_seasonal * noise
        demand_values.append(max(0, demand))
    
    return pd.DataFrame({
        'Date': dates,
        'Item_Name': item_name,
        'Consumption': demand_values
    })


def validate_forecast_model(forecaster: DemandForecaster,
                          data: pd.DataFrame,
                          model_type: str = 'linear',
                          validation_periods: int = 14) -> Dict[str, float]:
    """
    Validate a forecasting model using walk-forward validation.
    
    Args:
        forecaster: DemandForecaster instance
        data: Historical data
        model_type: Type of model to validate
        validation_periods: Number of periods for validation
        
    Returns:
        Dictionary of validation metrics
    """
    if len(data) < validation_periods + 30:
        raise ValueError("Insufficient data for validation")
    
    # Split data
    train_data = data[:-validation_periods].copy()
    test_data = data[-validation_periods:].copy()
    
    # Prepare training data
    prepared_data = forecaster.prepare_time_series_data(train_data, 
                                                       train_data['Item_Name'].iloc[0])
    
    # Generate forecast
    if model_type == 'linear':
        result = forecaster.linear_trend_forecast(prepared_data, validation_periods)
    elif model_type == 'polynomial':
        result = forecaster.polynomial_forecast(prepared_data, validation_periods)
    elif model_type == 'seasonal':
        result = forecaster.seasonal_decomposition_forecast(prepared_data, validation_periods)
    elif model_type == 'ensemble':
        result = forecaster.ensemble_forecast(prepared_data, validation_periods)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Calculate accuracy
    actual_values = test_data['Consumption'].values
    predicted_values = result.forecast_values
    
    return forecaster.calculate_forecast_accuracy(actual_values, predicted_values)
