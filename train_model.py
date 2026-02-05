import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pickle

# Load dataset
data = pd.read_csv("dataset.csv")

# Encode categorical columns
le_fuel = LabelEncoder()
le_renewable = LabelEncoder()

data["fuel_type"] = le_fuel.fit_transform(data["fuel_type"])
data["renewable_usage"] = le_renewable.fit_transform(data["renewable_usage"])

# Split features and target
X = data.drop("carbon_footprint", axis=1)
y = data["carbon_footprint"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Model evaluation
accuracy = r2_score(y_test, y_pred)

print("Model trained successfully")
print("Model accuracy (R2 Score):", accuracy)

# Save model and encoders
with open("carbon_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("fuel_encoder.pkl", "wb") as f:
    pickle.dump(le_fuel, f)

with open("renewable_encoder.pkl", "wb") as f:
    pickle.dump(le_renewable, f)
