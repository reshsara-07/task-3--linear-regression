import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Simple dataset
data = {
    "Size": [600, 800, 1000, 1200, 1500, 1800],
    "Price": [70000, 85000, 95000, 110000, 150000, 180000]
}

df = pd.DataFrame(data)

X = df[["Size"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_)

plt.scatter(X, y)
plt.plot(X, model.predict(X), linewidth=3)
plt.xlabel("House Size (sqft)")
plt.ylabel("Price")
plt.title("Simple Linear Regression")
plt.show()
