import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
import pandas as pd

# Load data
df = pd.read_csv("cancer.csv")

# Features and target
X = df[['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
        'smoothness_mean', 'compactness_mean', 'concavity_mean',
        'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean']]
y = df['diagnosis'].apply(lambda x: 1 if x == 'M' else 0)  # Convert labels

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
acc = model.score(X_test, y_test)

# Save both model and accuracy
joblib.dump((model, acc), "linear_model.pkl")
joblib.dump(list(X.columns), "columns.pkl")

print(f"✅ Model trained successfully! Accuracy: {acc:.2f}")
