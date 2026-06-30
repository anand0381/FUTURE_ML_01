"""
predict.py
==========
This module handles making predictions with the trained model
and forecasting future sales for the next 30 days.

Author: ML Engineer
Version: 1.0
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from datetime import datetime, timedelta
import os
import warnings

warnings.filterwarnings('ignore')

# Set style for plots
plt.rcParams['figure.figsize'] = (14, 6)


class SalesPredictor:
    """
    A class for making sales predictions and forecasting future sales.
    """
    
    def __init__(self, model_path='model/forecast_model.pkl', 
                 metadata_path='model/forecast_model_metadata.pkl'):
        """
        Initialize the SalesPredictor with a trained model.
        
        Parameters:
        -----------
        model_path : str
            Path to the trained model
        metadata_path : str
            Path to the model metadata
        """
        self.model = None
        self.metadata = None
        self.feature_columns = None
        self.last_date = None
        self.forecast_df = None
        
        self.load_model(model_path, metadata_path)
    
    def load_model(self, model_path, metadata_path):
        """
        Load trained model and metadata from disk.
        
        Parameters:
        -----------
        model_path : str
            Path to the trained model
        metadata_path : str
            Path to the model metadata
        """
        print(f"Loading model from {model_path}...")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model = joblib.load(model_path)
        print("✓ Model loaded successfully")
        
        if os.path.exists(metadata_path):
            self.metadata = joblib.load(metadata_path)
            self.feature_columns = self.metadata['feature_columns']
            print(f"✓ Metadata loaded: Features = {self.feature_columns}")
        else:
            # Default feature columns if metadata not found
            self.feature_columns = ['Year', 'Month', 'Day', 'DayOfWeek', 'Quarter', 'WeekOfYear']
            print("✓ Using default feature columns")
    
    def forecast_next_days(self, last_date, days=30):
        """
        Generate forecast for the next N days.
        
        Parameters:
        -----------
        last_date : str or datetime
            Last date in the original dataset
        days : int
            Number of days to forecast (default: 30)
        
        Returns:
        --------
        DataFrame
            Forecast data with dates and predicted sales
        """
        print(f"\nGenerating forecast for next {days} days...")
        
        # Convert last_date to datetime if string
        if isinstance(last_date, str):
            last_date = pd.to_datetime(last_date)
        
        self.last_date = last_date
        
        # Generate future dates
        future_dates = [last_date + timedelta(days=i) for i in range(1, days + 1)]
        
        # Create feature matrix for future dates
        features_list = []
        
        for date in future_dates:
            features = {
                'Year': date.year,
                'Month': date.month,
                'Day': date.day,
                'DayOfWeek': date.dayofweek,
                'Quarter': date.quarter,
                'WeekOfYear': date.isocalendar()[1]
            }
            features_list.append(features)
        
        X_future = pd.DataFrame(features_list)
        X_future = X_future[self.feature_columns]
        
        # Make predictions
        y_pred = self.model.predict(X_future)
        
        # Create forecast dataframe
        self.forecast_df = pd.DataFrame({
            'Date': future_dates,
            'Predicted_Sales': y_pred
        })
        
        print(f"✓ Forecast generated successfully")
        print(f"\nForecast Summary:")
        print(f"  - Average predicted sales: ${np.mean(y_pred):,.2f}")
        print(f"  - Minimum predicted sales: ${np.min(y_pred):,.2f}")
        print(f"  - Maximum predicted sales: ${np.max(y_pred):,.2f}")
        
        return self.forecast_df
    
    def save_forecast(self, output_path='predictions/forecast.csv'):
        """
        Save forecast to CSV file.
        
        Parameters:
        -----------
        output_path : str
            Path to save the forecast
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.forecast_df.to_csv(output_path, index=False)
        print(f"\n✓ Forecast saved to: {output_path}")
    
    def plot_forecast(self, historical_data=None, output_path='graphs/forecast.png'):
        """
        Plot forecast with historical data.
        
        Parameters:
        -----------
        historical_data : DataFrame, optional
            Historical sales data to plot alongside forecast
        output_path : str
            Path to save the plot
        """
        print(f"\nCreating forecast plot...")
        
        plt.figure(figsize=(16, 7))
        
        # Plot historical data if provided
        if historical_data is not None:
            plt.plot(historical_data.index, historical_data.values, 
                    label='Historical Sales', marker='o', linewidth=2, 
                    markersize=3, color='#2E86AB', alpha=0.8)
        
        # Plot forecast
        plt.plot(self.forecast_df['Date'], self.forecast_df['Predicted_Sales'],
                label='Predicted Sales (30 days)', marker='o', linewidth=2.5,
                markersize=5, color='#A23B72', linestyle='--')
        
        # Add confidence interval (simple approach)
        std_pred = np.std(self.forecast_df['Predicted_Sales'])
        upper_bound = self.forecast_df['Predicted_Sales'] + std_pred
        lower_bound = self.forecast_df['Predicted_Sales'] - std_pred
        
        plt.fill_between(self.forecast_df['Date'], lower_bound, upper_bound,
                         alpha=0.2, color='#A23B72', label='Confidence Interval')
        
        plt.title('Sales Forecast: Historical vs Predicted (30 Days)', 
                 fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Sales', fontsize=12)
        plt.legend(fontsize=11, loc='best')
        plt.grid(alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Forecast plot saved to: {output_path}")
        plt.close()


def load_historical_data(data_path):
    """
    Load historical sales data.
    
    Parameters:
    -----------
    data_path : str
        Path to the historical data CSV
    
    Returns:
    --------
    DataFrame
        Loaded historical data
    """
    data = pd.read_csv(data_path)
    
    # Auto-detect date and sales columns
    date_column = None
    sales_column = None
    
    for col in data.columns:
        if col.lower() in ['date', 'datetime', 'timestamp']:
            date_column = col
        if col.lower() in ['sales', 'revenue', 'amount', 'value']:
            sales_column = col
    
    if date_column and sales_column:
        data[date_column] = pd.to_datetime(data[date_column])
        data = data.sort_values(by=date_column)
        return data, date_column, sales_column
    
    return data, None, None


def main():
    """
    Main function to demonstrate the prediction pipeline.
    """
    print("\n" + "="*60)
    print("SALES FORECASTING - PREDICTION MODULE")
    print("="*60)
    
    # Initialize predictor
    predictor = SalesPredictor()
    
    # Load historical data
    data, date_col, sales_col = load_historical_data('dataset/sales.csv')
    
    if date_col and sales_col:
        # Get last date from historical data
        last_date = data[date_col].max()
        
        # Generate 30-day forecast
        forecast = predictor.forecast_next_days(last_date, days=30)
        
        # Display forecast
        print("\nForecast Results (first 10 days):")
        print(forecast.head(10).to_string(index=False))
        
        # Save forecast
        predictor.save_forecast()
        
        # Plot forecast with historical data
        predictor.plot_forecast(
            historical_data=data[sales_col],
            output_path='graphs/forecast.png'
        )
    
    print("\n" + "="*60)
    print("✓ PREDICTION COMPLETED SUCCESSFULLY!")
    print("="*60)


if __name__ == "__main__":
    main()
