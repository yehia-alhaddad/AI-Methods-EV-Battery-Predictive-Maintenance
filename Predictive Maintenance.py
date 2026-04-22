import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Improved Synthetic Data Generation
np.random.seed(42)

# Simulating data
n_samples = 1000
charge_cycles = np.random.lognormal(mean=6, sigma=1, size=n_samples).astype(int)
charge_cycles = np.clip(charge_cycles, 0, 2000)

temperature = np.random.normal(25, 5, n_samples)
temperature = np.clip(temperature, 15, 35)

age = np.random.randint(0, 10, n_samples)
age += (charge_cycles // 200)

remaining_capacity = (
    100 
    - (charge_cycles * 0.03)
    - (age * 3)
    - (temperature - 25) * 0.5
    + np.random.normal(0, 5, n_samples)
).clip(0, 100)

data = pd.DataFrame({
    'Charge Cycles': charge_cycles,
    'Temperature': temperature,
    'Age': age,
    'Remaining Capacity': remaining_capacity
})

# Step 2: Build a Regression Model
X = data[['Charge Cycles', 'Temperature', 'Age']]
y = data['Remaining Capacity']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Step 3: Model Selection and Evaluation
models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(),
    'Random Forest': RandomForestRegressor()
}

best_model = None
best_score = float('-inf')

for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    avg_cv_score = np.mean(cv_scores)
    print(f"{name} Average CV R² Score: {avg_cv_score:.2f}")
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"{name} Test Mean Squared Error: {mse:.2f}")
    print(f"{name} Test R² Score: {r2:.2f}\n")
    
    if r2 > best_score:
        best_score = r2
        best_model = model

# Step 4: Hyperparameter Tuning for Random Forest
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(RandomForestRegressor(), param_grid, cv=5, scoring='r2')
grid_search.fit(X_train, y_train)

best_rf_model = grid_search.best_estimator_
y_pred_rf = best_rf_model.predict(X_test)
mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print(f'Best Random Forest Model Test Mean Squared Error: {mse_rf:.2f}')
print(f'Best Random Forest Model Test R² Score: {r2_rf:.2f}')

# Step 5: Feature Importance
feature_importances = best_rf_model.feature_importances_
feature_names = data.columns[:-1]
importances_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})
importances_df = importances_df.sort_values(by='Importance', ascending=False)
print("\nFeature Importances:\n", importances_df)

# Step 6: Residual Analysis
residuals = y_test - y_pred_rf

# Plotting Residuals vs Predicted
plt.figure(figsize=(10, 6))
plt.scatter(y_pred_rf, residuals, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Remaining Capacity')
plt.ylabel('Residuals')
plt.title('Residuals vs Predicted Remaining Capacity')
plt.grid()
plt.show()

# Plotting Actual vs Predicted for the Best Model
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_rf, label='Predictions', color='blue', alpha=0.5)
plt.plot([0, 100], [0, 100], 'r--', label='Perfect Prediction')
plt.xlabel('Actual Remaining Capacity')
plt.ylabel('Predicted Remaining Capacity')
plt.title('Actual vs Predicted Remaining Capacity (Best Model)')
plt.legend()
plt.grid()
plt.show()

# New Graphs Added

# 1. Feature Distribution Histograms
plt.figure(figsize=(15, 5))

for i, feature in enumerate(data.columns[:-1], 1):
    plt.subplot(1, 3, i)
    plt.hist(data[feature], bins=30, alpha=0.7, color='blue', edgecolor='black')
    plt.title(f'Distribution of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Frequency')

plt.tight_layout()
plt.show()

# 2. Prediction Error Distribution
plt.figure(figsize=(10, 6))
plt.hist(residuals, bins=30, alpha=0.7, color='orange', edgecolor='black')
plt.axvline(0, color='red', linestyle='--')
plt.title('Distribution of Prediction Errors (Residuals)')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.grid()
plt.show()

# Final Prediction Output
average_prediction = np.mean(y_pred_rf)
print(f"\nAverage Predicted Remaining Capacity: {average_prediction:.2f} %")

# Conclusion
print("\nConclusion:")
print("Based on our predictive model for electric vehicle battery health, we can conclude the following:")
print("- The number of charge cycles significantly affects the battery's remaining capacity. As batteries undergo more charge cycles, their efficiency decreases.")
print("- The age of the battery also contributes to its remaining capacity, with older batteries retaining less capacity.")
print("- Temperature has a smaller impact compared to charge cycles and age, but it can still play a role in battery performance.")
print(f"The average predicted remaining capacity for the batteries in our test set is approximately {average_prediction:.2f}%.")
print("To maintain battery health, it is essential for electric vehicle owners to manage charging cycles carefully and consider the age of their batteries.")

# Battery Replacement Recommendation
replacement_threshold = 70  # threshold for battery replacement in percentage
if average_prediction < replacement_threshold:
    print(f"Recommendation: The average remaining capacity of {average_prediction:.2f}% is below the recommended threshold of {replacement_threshold}%. It is advisable to consider replacing the battery.")
else:
    print(f"Recommendation: The average remaining capacity of {average_prediction:.2f}% is above the recommended threshold of {replacement_threshold}%. The battery is still in good condition.")
