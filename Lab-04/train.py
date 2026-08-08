from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
import os

# Create a local folder to store the dataset
os.makedirs("data", exist_ok=True)

# Load Boston Housing dataset
boston = fetch_openml(
    name="boston",
    version=1,
    as_frame=True,
    data_home="./data"
)

# Features and target
X = boston.data
y = boston.target.astype(float)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Save the trained model
joblib.dump(model, "model.pkl")

print("Model trained successfully!")
print("model.pkl has been saved.")