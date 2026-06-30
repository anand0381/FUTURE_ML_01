"""
app.py
======
Flask web application for Sales and Demand Forecasting.
Provides a modern, responsive user interface for model training and prediction.

Author: ML Engineer
Version: 1.0
"""

from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import os
import joblib
from datetime import datetime, timedelta
from werkzeug.utils import secure_filename
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
import warnings

warnings.filterwarnings('ignore')

# Initialize Flask app
app = Flask(__name__)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'csv'}

# Create necessary directories
os.makedirs('uploads', exist_ok=True)
os.makedirs('predictions', exist_ok=True)
os.makedirs('graphs', exist_ok=True)
os.makedirs('model', exist_ok=True)

# Global variables for model and data
model = None
best_model_name = None
performance_metrics = None
preprocessed_data = None
feature_columns = None
sales_column = None


def allowed_file(filename):
    """Check if file has allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def auto_detect_columns(data):
    """
    Auto-detect Date and Sales columns.
    
    Returns:
    --------
    tuple: (date_column, sales_column)
    """
    date_column = None
    sales_column = None
    
    for col in data.columns:
        if col.lower() in ['date', 'datetime', 'timestamp']:
            date_column = col
        if col.lower() in ['sales', 'revenue', 'amount', 'value']:
            sales_column = col
    
    return date_column, sales_column


def preprocess_sales_data(data, date_col, sales_col):
    """
    Preprocess sales data for model training.
    
    Parameters:
    -----------
    data : DataFrame
        Raw sales data
    date_col : str
        Name of date column
    sales_col : str
        Name of sales column
    
    Returns:
    --------
    DataFrame
        Preprocessed data
    """
    # Handle missing values
    data = data.fillna(data.mean(numeric_only=True))
    
    # Remove duplicates
    data = data.drop_duplicates()
    
    # Convert to datetime
    data[date_col] = pd.to_datetime(data[date_col])
    
    # Sort by date
    data = data.sort_values(by=date_col).reset_index(drop=True)
    
    # Create time-based features
    data['Year'] = data[date_col].dt.year
    data['Month'] = data[date_col].dt.month
    data['Day'] = data[date_col].dt.day
    data['DayOfWeek'] = data[date_col].dt.dayofweek
    data['Quarter'] = data[date_col].dt.quarter
    data['WeekOfYear'] = data[date_col].dt.isocalendar().week
    
    return data


def train_models_api(X_train, X_test, y_train, y_test):
    """
    Train all three ML models and return performance metrics.
    
    Returns:
    --------
    dict: performance metrics and best model
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    models = {}
    metrics = {}
    best_score = -np.inf
    best_model = None
    best_name = None
    
    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    
    lr_metrics = {
        'MAE': mean_absolute_error(y_test, y_pred),
        'MSE': mean_squared_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred)
    }
    models['Linear Regression'] = lr
    metrics['Linear Regression'] = lr_metrics
    
    if lr_metrics['R2'] > best_score:
        best_score = lr_metrics['R2']
        best_model = lr
        best_name = 'Linear Regression'
    
    # Decision Tree
    dt = DecisionTreeRegressor(random_state=42, max_depth=10)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)
    
    dt_metrics = {
        'MAE': mean_absolute_error(y_test, y_pred),
        'MSE': mean_squared_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred)
    }
    models['Decision Tree'] = dt
    metrics['Decision Tree'] = dt_metrics
    
    if dt_metrics['R2'] > best_score:
        best_score = dt_metrics['R2']
        best_model = dt
        best_name = 'Decision Tree'
    
    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=15)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    rf_metrics = {
        'MAE': mean_absolute_error(y_test, y_pred),
        'MSE': mean_squared_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred)
    }
    models['Random Forest'] = rf
    metrics['Random Forest'] = rf_metrics
    
    if rf_metrics['R2'] > best_score:
        best_score = rf_metrics['R2']
        best_model = rf
        best_name = 'Random Forest'
    
    return models, metrics, best_model, best_name


def plot_to_base64(plt_figure):
    """
    Convert matplotlib figure to base64 for embedding in HTML.
    
    Returns:
    --------
    str: base64 encoded image
    """
    img = BytesIO()
    plt_figure.savefig(img, format='png', bbox_inches='tight', dpi=100)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close(plt_figure)
    return plot_url


@app.route('/')
def home():
    """Render home page."""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """
    Handle CSV file upload and data preprocessing.
    """
    global preprocessed_data, feature_columns, sales_column
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Only CSV files are allowed'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Load and preprocess data
        data = pd.read_csv(filepath)
        
        # Auto-detect columns
        date_col, sales_col = auto_detect_columns(data)
        
        if not date_col or not sales_col:
            return jsonify({
                'error': 'Could not auto-detect Date and Sales columns. '
                         'Please rename columns to "Date" and "Sales".'
            }), 400
        
        sales_column = sales_col
        
        # Preprocess data
        data = preprocess_sales_data(data, date_col, sales_col)
        preprocessed_data = data
        feature_columns = ['Year', 'Month', 'Day', 'DayOfWeek', 'Quarter', 'WeekOfYear']
        
        # Generate summary statistics
        summary = {
            'rows': len(data),
            'columns': len(data.columns),
            'date_range': f"{data[date_col].min().strftime('%Y-%m-%d')} to {data[date_col].max().strftime('%Y-%m-%d')}",
            'sales_mean': float(data[sales_col].mean()),
            'sales_min': float(data[sales_col].min()),
            'sales_max': float(data[sales_col].max()),
            'sales_std': float(data[sales_col].std())
        }
        
        return jsonify({
            'success': True,
            'message': 'File uploaded and processed successfully',
            'summary': summary
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/train', methods=['POST'])
def train():
    """
    Train machine learning models.
    """
    global model, best_model_name, performance_metrics
    
    try:
        if preprocessed_data is None:
            return jsonify({'error': 'Please upload and process a CSV file first'}), 400
        
        # Prepare features
        X = preprocessed_data[feature_columns].copy()
        y = preprocessed_data[sales_column].copy()
        
        # Train-test split
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train models
        models, metrics, best_model, best_name = train_models_api(X_train, X_test, y_train, y_test)
        
        model = best_model
        best_model_name = best_name
        performance_metrics = metrics
        
        # Save model
        model_path = 'model/forecast_model.pkl'
        joblib.dump(best_model, model_path)
        
        # Format metrics for response
        formatted_metrics = {}
        for model_name, model_metrics in metrics.items():
            formatted_metrics[model_name] = {
                'MAE': f"{model_metrics['MAE']:.2f}",
                'MSE': f"{model_metrics['MSE']:.2f}",
                'RMSE': f"{model_metrics['RMSE']:.2f}",
                'R2': f"{model_metrics['R2']:.4f}"
            }
        
        return jsonify({
            'success': True,
            'message': 'Models trained successfully',
            'best_model': best_name,
            'metrics': formatted_metrics
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/forecast', methods=['POST'])
def forecast():
    """
    Generate sales forecast for next 30 days.
    """
    try:
        if model is None:
            return jsonify({'error': 'Please train a model first'}), 400
        
        if preprocessed_data is None:
            return jsonify({'error': 'No data available'}), 400
        
        # Get last date from preprocessed data
        date_col = None
        for col in preprocessed_data.columns:
            if col.lower() in ['date', 'datetime', 'timestamp']:
                date_col = col
                break
        
        if not date_col:
            return jsonify({'error': 'Date column not found'}), 400
        
        last_date = preprocessed_data[date_col].max()
        
        # Generate future dates and features
        future_dates = []
        features_list = []
        
        for i in range(1, 31):  # Next 30 days
            date = last_date + timedelta(days=i)
            future_dates.append(date)
            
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
        X_future = X_future[feature_columns]
        
        # Make predictions
        predictions = model.predict(X_future)
        
        # Create forecast dataframe
        forecast_df = pd.DataFrame({
            'Date': [d.strftime('%Y-%m-%d') for d in future_dates],
            'Predicted_Sales': predictions
        })
        
        # Save forecast
        forecast_path = 'predictions/forecast.csv'
        forecast_df.to_csv(forecast_path, index=False)
        
        return jsonify({
            'success': True,
            'message': 'Forecast generated successfully',
            'forecast': forecast_df.to_dict('records'),
            'forecast_file': forecast_path
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/visualize', methods=['GET'])
def visualize():
    """
    Generate and return visualizations.
    """
    try:
        if preprocessed_data is None:
            return jsonify({'error': 'No data available'}), 400
        
        # Auto-detect columns
        date_col = None
        for col in preprocessed_data.columns:
            if col.lower() in ['date', 'datetime', 'timestamp']:
                date_col = col
                break
        
        visualizations = {}
        
        # Sales Trend
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(preprocessed_data[date_col], preprocessed_data[sales_column], 
               linewidth=2, color='#2E86AB')
        ax.set_title('Sales Trend Over Time', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Sales')
        ax.grid(alpha=0.3)
        plt.xticks(rotation=45)
        visualizations['trend'] = plot_to_base64(fig)
        
        # Monthly Sales
        monthly_sales = preprocessed_data.groupby('Month')[sales_column].sum()
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(monthly_sales.index, monthly_sales.values, color='#A23B72', alpha=0.8)
        ax.set_title('Total Sales by Month', fontsize=14, fontweight='bold')
        ax.set_xlabel('Month')
        ax.set_ylabel('Total Sales')
        ax.grid(axis='y', alpha=0.3)
        visualizations['monthly'] = plot_to_base64(fig)
        
        # Sales Distribution
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.hist(preprocessed_data[sales_column], bins=30, color='#F18F01', 
               alpha=0.7, edgecolor='black')
        ax.set_title('Distribution of Sales', fontsize=14, fontweight='bold')
        ax.set_xlabel('Sales')
        ax.set_ylabel('Frequency')
        ax.grid(axis='y', alpha=0.3)
        visualizations['distribution'] = plot_to_base64(fig)
        
        # Correlation Heatmap
        numeric_data = preprocessed_data.select_dtypes(include=[np.number])
        correlation = numeric_data.corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=1, ax=ax, cbar_kws={"shrink": 0.8})
        ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold')
        visualizations['correlation'] = plot_to_base64(fig)
        
        return jsonify({
            'success': True,
            'visualizations': visualizations
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/download-forecast', methods=['GET'])
def download_forecast():
    """
    Download forecast as CSV file.
    """
    try:
        forecast_path = 'predictions/forecast.csv'
        if not os.path.exists(forecast_path):
            return jsonify({'error': 'Forecast not available'}), 404
        
        return send_file(
            forecast_path,
            mimetype='text/csv',
            as_attachment=True,
            download_name='forecast.csv'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/download-model', methods=['GET'])
def download_model():
    """
    Download trained model as PKL file.
    """
    try:
        model_path = 'model/forecast_model.pkl'
        if not os.path.exists(model_path):
            return jsonify({'error': 'Model not available'}), 404
        
        return send_file(
            model_path,
            mimetype='application/octet-stream',
            as_attachment=True,
            download_name='forecast_model.pkl'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/stats', methods=['GET'])
def get_stats():
    """
    Get current statistics and model information.
    """
    try:
        stats = {
            'data_loaded': preprocessed_data is not None,
            'model_trained': model is not None,
            'best_model': best_model_name,
            'metrics': performance_metrics
        }
        return jsonify(stats)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Resource not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    # Run Flask app in debug mode
    app.run(debug=True, host='0.0.0.0', port=5000)
