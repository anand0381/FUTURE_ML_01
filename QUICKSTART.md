# 🚀 Quick Start Guide

## Complete Setup in 5 Minutes

### Windows Users

#### Step 1: Open Command Prompt
1. Press `Win + R`
2. Type `cmd` and press Enter
3. Navigate to the project:
```bash
cd Desktop\Sales_Forecasting
```

#### Step 2: Create Virtual Environment
```bash
python -m venv venv
```

#### Step 3: Activate Virtual Environment
```bash
venv\Scripts\activate
```
You should see `(venv)` in your command prompt.

#### Step 4: Install Dependencies
```bash
pip install -r requirements.txt
```
This will install all required packages (Pandas, NumPy, Flask, Scikit-learn, etc.)

#### Step 5: Train Initial Model
```bash
python train_model.py
```
This trains the model using the sample dataset. You'll see:
- Data preprocessing information
- Exploratory Data Analysis outputs
- Model training progress
- Performance metrics comparison
- Graphs saved to `graphs/` folder

#### Step 6: Launch Web Application
```bash
python app.py
```

#### Step 7: Open in Browser
1. Open your web browser (Chrome, Edge, Firefox, Safari)
2. Go to: `http://localhost:5000`
3. You should see the Sales Forecasting interface

---

### macOS/Linux Users

#### Step 1: Open Terminal
1. Press `Cmd + Space`
2. Type `terminal` and press Enter
3. Navigate to the project:
```bash
cd Desktop/Sales_Forecasting
```

#### Step 2: Create Virtual Environment
```bash
python3 -m venv venv
```

#### Step 3: Activate Virtual Environment
```bash
source venv/bin/activate
```
You should see `(venv)` in your terminal.

#### Step 4: Install Dependencies
```bash
pip install -r requirements.txt
```

#### Step 5: Train Initial Model
```bash
python3 train_model.py
```

#### Step 6: Launch Web Application
```bash
python3 app.py
```

#### Step 7: Open in Browser
Go to: `http://localhost:5000`

---

## Using the Web Application

### Step 1: Upload Your CSV File
- **Option A**: Click on the upload area
- **Option B**: Drag and drop your CSV file

Your CSV should have columns: `Date` and `Sales`

**Example format:**
```
Date,Sales
2023-01-01,1500
2023-01-02,1600
```

### Step 2: Review Dataset Summary
- Check number of records
- Verify date range
- Review average and range of sales

### Step 3: Train Models
- Click **"Train Models"** button
- System trains 3 algorithms:
  - Linear Regression
  - Decision Tree
  - Random Forest
- Best model is automatically selected

### Step 4: View Visualizations
- Sales Trend over time
- Monthly Sales breakdown
- Sales Distribution
- Correlation Heatmap

### Step 5: Generate Forecast
- Click **"Generate Forecast"** button
- Get predictions for next 30 days
- View results in table format

### Step 6: Download Results
- **Download Forecast CSV**: Get predictions as CSV file
- **Download Model**: Save trained model for future use

---

## Common Commands Reference

```bash
# Activate virtual environment
venv\Scripts\activate              # Windows
source venv/bin/activate           # macOS/Linux

# Deactivate virtual environment
deactivate

# Install dependencies
pip install -r requirements.txt

# Train model
python train_model.py

# Generate predictions
python predict.py

# Run web app
python app.py

# Access web interface
# Open browser and go to: http://localhost:5000
```

---

## Stopping the Application

### To stop the Flask server:
1. In the terminal, press `Ctrl + C`
2. Confirm by pressing `Y` or `Yes` if prompted

### To deactivate virtual environment:
```bash
deactivate
```

---

## Troubleshooting

### Issue: "python: command not found"
**Solution**: Use `python3` instead (especially on macOS)
```bash
python3 -m venv venv
python3 train_model.py
python3 app.py
```

### Issue: "ModuleNotFoundError"
**Solution**: Ensure virtual environment is activated
```bash
# Check if (venv) appears in your prompt
# If not, activate it:
venv\Scripts\activate              # Windows
source venv/bin/activate           # macOS/Linux

# Then install again:
pip install -r requirements.txt
```

### Issue: Port 5000 already in use
**Solution**: Either:
1. Kill the existing process:
```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# macOS/Linux
lsof -i :5000
kill -9 <PID>
```
2. Or use a different port by editing `app.py` line:
```python
app.run(debug=True, host='0.0.0.0', port=5001)  # Change 5000 to 5001
```

### Issue: "Address already in use" when running train_model.py
**Solution**: Make sure Flask app is not running; stop it with `Ctrl + C`

### Issue: CSV file won't upload
**Solution**: 
- Ensure file has columns named "Date" and "Sales"
- Save as CSV format (not Excel)
- Check file encoding (should be UTF-8)

### Issue: Model training very slow
**Solution**: This is normal, especially on first run. Random Forest can take 30-60 seconds on average hardware.

---

## File Descriptions

| File | Purpose |
|------|---------|
| `app.py` | Flask web server and API endpoints |
| `train_model.py` | Model training and EDA |
| `predict.py` | Prediction and forecasting |
| `requirements.txt` | Python dependencies |
| `README.md` | Full documentation |
| `templates/index.html` | Web interface |
| `static/style.css` | Web styling |
| `dataset/sales.csv` | Sample data |
| `model/` | Saved models (generated) |
| `predictions/` | Forecast outputs (generated) |
| `graphs/` | Visualizations (generated) |

---

## Next Steps

1. ✅ **Complete the Quick Start** - Get the app running
2. 📖 **Read README.md** - Understand project details
3. 💻 **Test with Sample Data** - Use included dataset
4. 📊 **Upload Your Data** - Try with your own CSV
5. 🔍 **Explore Code** - Read through all files
6. 🎨 **Customize** - Modify to your needs
7. 🚀 **Deploy** - Put on GitHub and share!

---

## Tips for Best Results

1. **Data Quality**: Cleaner data = better predictions
2. **Data Quantity**: More data (100+ records) improves accuracy
3. **Regular Updates**: Retrain model with new data monthly
4. **Business Context**: Understand seasonal patterns in your sales
5. **Validation**: Compare forecasts with actual results

---

## Getting Help

If something doesn't work:
1. Check the Troubleshooting section above
2. Read the detailed README.md
3. Review code comments in Python files
4. Test with the sample dataset first
5. Verify all dependencies are installed

---

## Project Ready! ✅

Your Sales Forecasting system is now ready to use. 

**Next action**: Run the commands above and open the web interface!

Enjoy forecasting! 🚀📈
