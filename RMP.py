import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Example of a simulated geological dataset
# Let's assume we have the following columns:
# 'rock_composition', 'depth', 'latitude', 'longitude', 'proximity_to_mine', 'outcome'

# Create a sample dataset (In a real case, you'd load your dataset here)
np.random.seed(42)

# Simulated features and outcomes (1 = mine, 0 = rock)
data = {
    'rock_composition': np.random.uniform(0, 100, 1000),  # percentage of minerals in rock
    'depth': np.random.uniform(0, 5000, 1000),  # Depth of rock (in meters)
    'latitude': np.random.uniform(-90, 90, 1000),  # Latitude
    'longitude': np.random.uniform(-180, 180, 1000),  # Longitude
    'proximity_to_mine': np.random.uniform(0, 100, 1000),  # Distance to nearest mining site (km)
    'outcome': np.random.choice([0, 1], 1000)  # 0 = rock, 1 = mine
}

df = pd.DataFrame(data)

# Features (X) and Target (y)
X = df.drop('outcome', axis=1)
y = df['outcome']

# Split into training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model: Using Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy*100:.2f}%")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Feature Importance (optional, to understand which features are important)
feature_importances = model.feature_importances_
features = X.columns

# Plot feature importance
plt.barh(features, feature_importances)
plt.xlabel('Feature Importance')
plt.title('Feature Importance for Rock vs. Mine Prediction')
plt.show()

# Example: Predict for a new region (Hypothetical values)
new_data = np.array([[50, 3000, 34.0522, -118.2437, 30]])  # Rock composition, depth, latitude, longitude, proximity
predicted_outcome = model.predict(new_data)

if predicted_outcome[0] == 1:
    print("Prediction: Mine (likely to contain valuable minerals)")
else:
    print("Prediction: Rock (no valuable minerals detected)")
