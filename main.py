import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load Dataset
df = pd.read_csv('train.csv')
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.describe())


# ── EDA: Visualizations ──────────────────────────────

# 1. Distribution of Sale Prices
plt.figure(figsize=(8,5))
sns.histplot(df['SalePrice'], bins=30, color='steelblue')
plt.title('Distribution of Sale Prices')
plt.xlabel('Sale Price')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('plot1_price_distribution.png')
plt.show()
print("Plot 1 saved!")

# 2. Living Area vs Sale Price
plt.figure(figsize=(8,5))
sns.scatterplot(x='GrLivArea', y='SalePrice', data=df, color='coral')
plt.title('Living Area vs Sale Price')
plt.xlabel('Living Area (sq ft)')
plt.ylabel('Sale Price')
plt.tight_layout()
plt.savefig('plot2_area_vs_price.png')
plt.show()
print("Plot 2 saved!")

# 3. Overall Quality vs Sale Price
plt.figure(figsize=(8,5))
sns.boxplot(x='OverallQual', y='SalePrice', data=df, palette='Blues')
plt.title('Overall Quality vs Sale Price')
plt.xlabel('Quality (1-10)')
plt.ylabel('Sale Price')
plt.tight_layout()
plt.savefig('plot3_quality_vs_price.png')
plt.show()
print("Plot 3 saved!")


# ── Machine Learning Model ───────────────────────────

# 1. Prepare Data
df_model = pd.get_dummies(df, columns=['Neighborhood', 'HouseStyle'])
X = df_model.drop(['Id', 'SalePrice'], axis=1)
y = df_model['SalePrice']

# 2. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 3. Train Model
model = LinearRegression()
model.fit(X_train, y_train)
print("\nModel trained!")

# 4. Predict
y_pred = model.predict(X_test)

# 5. Evaluate
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"\nResults:")
print(f"Mean Absolute Error : ${mae:,.0f}")
print(f"R² Score            : {r2:.4f}")

# 6. Actual vs Predicted Plot
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred, color='steelblue', alpha=0.6)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--')
plt.title('Actual vs Predicted Prices')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.tight_layout()
plt.savefig('plot4_actual_vs_predicted.png')
plt.show()
print("Plot 4 saved!")