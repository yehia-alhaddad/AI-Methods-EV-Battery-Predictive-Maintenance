# EV Battery Predictive Maintenance

Machine learning regression pipeline for forecasting electric vehicle (EV) battery remaining capacity and maintenance needs from operational telemetry (charge cycles, temperature, and battery age).

## Technical Implementation (`Predictive Maintenance.py`)
- **Synthetic Telemetry Generation:** 1,000-sample dataset modeling non-linear battery degradation across charge cycles, ambient temperature, and age (`simulated_battery_data.csv`).
- **Feature Scaling:** `StandardScaler` normalization prior to model training.
- **Models Benchmarked:**
  - Linear Regression, Ridge, and Lasso Regression
  - Decision Tree Regressor
  - Random Forest Regressor (with `GridSearchCV` hyperparameter tuning and `cross_val_score`)
- **Evaluation Metrics:** Mean Squared Error (MSE) and ^2$ score.

## Tech Stack
- Python 3, Scikit-learn, Pandas, NumPy, Matplotlib

## Team
Developed collaboratively by Group 13.