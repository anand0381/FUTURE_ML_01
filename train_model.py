"""
train_model.py
==============
This module handles data loading, preprocessing, exploratory data analysis,
and training of machine learning models for sales forecasting.

Author: ML Engineer
Version: 1.0
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import warnings

warnings.filterwarnings('ignore')

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class SalesForecaster:
    """
    A comprehensive class for sales data preprocessing, analysis, and model training.
    """
    
    def __init__(self, data_path=None):
        """
        Initialize the SalesForecaster with optional data path.
        
        Parameters:
        -----------
        data_path : str, optional
            Path to the CSV file containing sales data
        """
        self.data = None
        self.features = None
        self.target = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.performance_metrics = {}
        self.best_model = None
        self.best_model_name = None
        
        if data_path:
            self.load_data(data_path)
    
    def load_data(self, data_path):
        """
        Load CSV data and automatically detect Date and Sales columns.
        
        Parameters:
        -----------
        data_path : str
            Path to the CSV file
            
        Returns:
        --------
        DataFrame
            Loaded data
        """
        print(f"Loading data from {data_path}...")
        self.data = pd.read_csv(data_path)
        print(f"Data shape: {self.data.shape}")
        print(f"Columns: {list(self.data.columns)}")
        
        # Auto-detect Date column
        date_column = None
        for col in self.data.columns:
            if col.lower() in ['date', 'datetime', 'timestamp']:
                date_column = col
                break
        
        # Auto-detect Sales column
        sales_column = None
        for col in self.data.columns:
            if col.lower() in ['sales', 'revenue', 'amount', 'value']:
                sales_column = col
                break
        
        if date_column:
            print(f"✓ Detected Date column: {date_column}")
        else:
            raise ValueError("No Date column found. Please rename a column to 'Date'.")
        
        if sales_column:
            print(f"✓ Detected Sales column: {sales_column}")
        else:
            raise ValueError("No Sales column found. Please rename a column to 'Sales'.")
        
        self.date_column = date_column
        self.sales_column = sales_column
        
        return self.data
    
    def preprocess_data(self):
        """
        Perform complete data preprocessing:
        - Handle missing values
        - Remove duplicates
        - Convert Date to datetime
        - Sort by date
        - Create time-based features
        """
        print("\n" + "="*60)
        print("DATA PREPROCESSING")
        print("="*60)
        
        # Display initial info
        print("\n1. Initial Data Info:")
        print(f"   - Shape: {self.data.shape}")
        print(f"   - Missing values:\n{self.data.isnull().sum()}")
        
        # Handle missing values
        print("\n2. Handling Missing Values:")
        missing_before = self.data.isnull().sum().sum()
        self.data = self.data.fillna(self.data.mean(numeric_only=True))
        missing_after = self.data.isnull().sum().sum()
        print(f"   - Missing values removed: {missing_before - missing_after}")
        
        # Remove duplicates
        print("\n3. Removing Duplicates:")
        duplicates_before = len(self.data)
        self.data = self.data.drop_duplicates()
        duplicates_after = len(self.data)
        print(f"   - Duplicate rows removed: {duplicates_before - duplicates_after}")
        
        # Convert Date to datetime
        print("\n4. Converting Date to Datetime:")
        self.data[self.date_column] = pd.to_datetime(self.data[self.date_column])
        print(f"   - Date format: {self.data[self.date_column].dtype}")
        
        # Sort by date
        print("\n5. Sorting by Date:")
        self.data = self.data.sort_values(by=self.date_column).reset_index(drop=True)
        print(f"   - Date range: {self.data[self.date_column].min()} to {self.data[self.date_column].max()}")
        
        # Create time-based features
        print("\n6. Creating Time-Based Features:")
        self.data['Year'] = self.data[self.date_column].dt.year
        self.data['Month'] = self.data[self.date_column].dt.month
        self.data['Day'] = self.data[self.date_column].dt.day
        self.data['DayOfWeek'] = self.data[self.date_column].dt.dayofweek
        self.data['Quarter'] = self.data[self.date_column].dt.quarter
        self.data['WeekOfYear'] = self.data[self.date_column].dt.isocalendar().week
        
        feature_columns = ['Year', 'Month', 'Day', 'DayOfWeek', 'Quarter', 'WeekOfYear']
        print(f"   - Created features: {', '.join(feature_columns)}")
        
        print("\nPreprocessing completed successfully!")
        return self.data
    
    def exploratory_data_analysis(self):
        """
        Perform comprehensive exploratory data analysis.
        """
        print("\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS (EDA)")
        print("="*60)
        
        # Dataset Information
        print("\n1. Dataset Information:")
        print(f"   - Shape: {self.data.shape}")
        print(f"   - Columns: {list(self.data.columns)}")
        print(f"   - Data types:\n{self.data.dtypes}")
        
        # Summary Statistics
        print("\n2. Summary Statistics:")
        print(self.data[[self.sales_column]].describe())
        
        # Create visualizations
        os.makedirs('graphs', exist_ok=True)
        
        # Sales Trend
        print("\n3. Creating Sales Trend Plot...")
        plt.figure(figsize=(14, 6))
        plt.plot(self.data[self.date_column], self.data[self.sales_column], 
                 linewidth=2, color='#2E86AB')
        plt.title('Sales Trend Over Time', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Sales', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('graphs/sales_trend.png', dpi=300, bbox_inches='tight')
        print("   ✓ Saved: graphs/sales_trend.png")
        plt.close()
        
        # Monthly Sales
        print("4. Creating Monthly Sales Plot...")
        monthly_sales = self.data.groupby('Month')[self.sales_column].sum()
        plt.figure(figsize=(12, 6))
        plt.bar(monthly_sales.index, monthly_sales.values, color='#A23B72', alpha=0.8)
        plt.title('Total Sales by Month', fontsize=16, fontweight='bold')
        plt.xlabel('Month', fontsize=12)
        plt.ylabel('Total Sales', fontsize=12)
        plt.xticks(range(1, 13))
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('graphs/monthly_sales.png', dpi=300, bbox_inches='tight')
        print("   ✓ Saved: graphs/monthly_sales.png")
        plt.close()
        
        # Sales Distribution
        print("5. Creating Sales Distribution Plot...")
        plt.figure(figsize=(12, 6))
        plt.hist(self.data[self.sales_column], bins=30, color='#F18F01', alpha=0.7, edgecolor='black')
        plt.title('Distribution of Sales', fontsize=16, fontweight='bold')
        plt.xlabel('Sales', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('graphs/sales_distribution.png', dpi=300, bbox_inches='tight')
        print("   ✓ Saved: graphs/sales_distribution.png")
        plt.close()
        
        # Correlation Heatmap
        print("6. Creating Correlation Heatmap...")
        numeric_data = self.data.select_dtypes(include=[np.number])
        correlation = numeric_data.corr()
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, 
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Correlation Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('graphs/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        print("   ✓ Saved: graphs/correlation_heatmap.png")
        plt.close()
        
        print("\nEDA completed successfully!")
    
    def prepare_features(self):
        """
        Prepare features for model training.
        """
        print("\n" + "="*60)
        print("PREPARING FEATURES")
        print("="*60)
        
        # Select feature columns
        feature_columns = ['Year', 'Month', 'Day', 'DayOfWeek', 'Quarter', 'WeekOfYear']
        self.X = self.data[feature_columns].copy()
        self.y = self.data[self.sales_column].copy()
        
        print(f"\nFeatures: {feature_columns}")
        print(f"Target: {self.sales_column}")
        print(f"Feature matrix shape: {self.X.shape}")
        print(f"Target shape: {self.y.shape}")
        
        return self.X, self.y
    
    def train_test_split_data(self, test_size=0.2, random_state=42):
        """
        Split data into training and testing sets.
        
        Parameters:
        -----------
        test_size : float
            Proportion of test data
        random_state : int
            Random seed for reproducibility
        """
        print(f"\nSplitting data: {(1-test_size)*100:.0f}% train, {test_size*100:.0f}% test")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )
        
        print(f"Training set size: {len(self.X_train)}")
        print(f"Testing set size: {len(self.X_test)}")
    
    def train_models(self):
        """
        Train multiple machine learning models.
        """
        print("\n" + "="*60)
        print("TRAINING MACHINE LEARNING MODELS")
        print("="*60)
        
        # Linear Regression
        print("\n1. Training Linear Regression...")
        lr_model = LinearRegression()
        lr_model.fit(self.X_train, self.y_train)
        self.models['Linear Regression'] = lr_model
        print("   ✓ Linear Regression trained successfully")
        
        # Decision Tree Regressor
        print("\n2. Training Decision Tree Regressor...")
        dt_model = DecisionTreeRegressor(random_state=42, max_depth=10)
        dt_model.fit(self.X_train, self.y_train)
        self.models['Decision Tree'] = dt_model
        print("   ✓ Decision Tree Regressor trained successfully")
        
        # Random Forest Regressor
        print("\n3. Training Random Forest Regressor...")
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42, 
                                         max_depth=15, n_jobs=-1)
        rf_model.fit(self.X_train, self.y_train)
        self.models['Random Forest'] = rf_model
        print("   ✓ Random Forest Regressor trained successfully")
        
        print("\nAll models trained successfully!")
    
    def evaluate_models(self):
        """
        Evaluate and compare all trained models.
        """
        print("\n" + "="*60)
        print("MODEL EVALUATION AND COMPARISON")
        print("="*60)
        
        best_score = -np.inf
        
        for model_name, model in self.models.items():
            print(f"\n{model_name}:")
            print("-" * 40)
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            
            # Calculate metrics
            mae = mean_absolute_error(self.y_test, y_pred)
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(self.y_test, y_pred)
            
            # Store metrics
            self.performance_metrics[model_name] = {
                'MAE': mae,
                'MSE': mse,
                'RMSE': rmse,
                'R2_Score': r2
            }
            
            print(f"  MAE (Mean Absolute Error):  {mae:,.2f}")
            print(f"  MSE (Mean Squared Error):   {mse:,.2f}")
            print(f"  RMSE (Root Mean Squared Error): {rmse:,.2f}")
            print(f"  R² Score:                   {r2:.4f}")
            
            # Select best model
            if r2 > best_score:
                best_score = r2
                self.best_model = model
                self.best_model_name = model_name
        
        print("\n" + "="*60)
        print(f"✓ BEST MODEL: {self.best_model_name} (R² Score: {best_score:.4f})")
        print("="*60)
    
    def save_best_model(self, model_path='model/forecast_model.pkl'):
        """
        Save the best trained model using joblib.
        
        Parameters:
        -----------
        model_path : str
            Path to save the model
        """
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(self.best_model, model_path)
        print(f"\n✓ Best model saved to: {model_path}")
        
        # Save metadata
        metadata = {
            'model_name': self.best_model_name,
            'feature_columns': self.X.columns.tolist(),
            'performance_metrics': self.performance_metrics[self.best_model_name]
        }
        metadata_path = model_path.replace('.pkl', '_metadata.pkl')
        joblib.dump(metadata, metadata_path)
        print(f"✓ Model metadata saved to: {metadata_path}")
    
    def plot_actual_vs_predicted(self):
        """
        Plot actual vs predicted sales.
        """
        print("\n7. Creating Actual vs Predicted Plot...")
        
        y_pred = self.best_model.predict(self.X_test)
        
        plt.figure(figsize=(14, 6))
        plt.plot(range(len(self.y_test)), self.y_test.values, 
                label='Actual Sales', marker='o', linewidth=2, markersize=4)
        plt.plot(range(len(y_pred)), y_pred, 
                label='Predicted Sales', marker='s', linewidth=2, markersize=4)
        plt.title('Actual vs Predicted Sales', fontsize=16, fontweight='bold')
        plt.xlabel('Test Sample', fontsize=12)
        plt.ylabel('Sales', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('graphs/actual_vs_predicted.png', dpi=300, bbox_inches='tight')
        print("   ✓ Saved: graphs/actual_vs_predicted.png")
        plt.close()


def main():
    """
    Main function to execute the complete forecasting pipeline.
    """
    print("\n" + "="*60)
    print("SALES AND DEMAND FORECASTING SYSTEM")
    print("="*60)
    
    # Initialize forecaster
    forecaster = SalesForecaster('dataset/sales.csv')
    
    # Preprocess data
    forecaster.preprocess_data()
    
    # Exploratory Data Analysis
    forecaster.exploratory_data_analysis()
    
    # Prepare features
    forecaster.prepare_features()
    
    # Split data
    forecaster.train_test_split_data()
    
    # Train models
    forecaster.train_models()
    
    # Evaluate models
    forecaster.evaluate_models()
    
    # Save best model
    forecaster.save_best_model()
    
    # Plot actual vs predicted
    forecaster.plot_actual_vs_predicted()
    
    print("\n" + "="*60)
    print("✓ MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nNext steps:")
    print("1. Run 'python app.py' to start the Flask web application")
    print("2. Upload your own CSV file or use the default dataset")
    print("3. Train the model and view predictions")


if __name__ == "__main__":
    main()
