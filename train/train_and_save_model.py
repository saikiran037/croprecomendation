import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import joblib
import os

# Load the dataset
df = pd.read_csv('Crop_recommendation.csv')

# Features and target
X = df.drop('label', axis=1)
y = df['label']

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Train XGBoost model
model = xgb.XGBClassifier()
model.fit(X_train, y_train)

# Create model directory if not exists
os.makedirs('../model', exist_ok=True)

# Save the model
joblib.dump(model, '../model/xgboost_model.pkl')

# Save the label encoder
joblib.dump(le, '../model/label_encoder.pkl')

print("✅ Model and label encoder saved successfully!")
