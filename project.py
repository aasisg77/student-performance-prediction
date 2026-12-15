import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("student-mat.csv")
print(df.head())

print(df.info())
print(df.describe())

print(df.isnull().sum())
df= df.dropna()

print(df[['studytime', 'G3']].describe())

print(df[['studytime', 'G3']].corr())

plt.scatter(df['studytime'], df['G3'])
plt.xlabel("Study Time")
plt.ylabel("Final Grade")
plt.title("Study Time vs Final Grade")
plt.show()

plt.hist(df['G3'], bins=20)
plt.xlabel("Final Grade")
plt.ylabel("Frequency")
plt.title("Distribution of Final Grades")
plt.show()

features = ['studytime', 'absences', 'G1', 'G2']

X = df[features]
y = df['G3']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)

pred_lr = lr.predict(X_test)

mse_lr = mean_squared_error(y_test, pred_lr)
r2_lr = r2_score(y_test, pred_lr)

print("Linear Regression MSE:", mse_lr)
print("Linear Regression R2:", r2_lr)


rf= RandomForestRegressor()

rf.fit(X_train, y_train)

pred_rf= rf.predict(X_test)

mse_rf = mean_squared_error(y_test, pred_rf)
r2_rf = r2_score(y_test, pred_rf)

print("Random Forest MSE:", mse_rf)
print("Random Forest R2:", r2_rf)

print("\n---Model Comparison---")
if r2_rf>r2_lr:
    print("Random Forest performs better")
else:
    print("Linear Regression performs better")