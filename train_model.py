import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("data/Salary Data.csv")

# Remove empty rows
df.dropna(inplace=True)

# Features and target
X = df.drop("Salary", axis=1)
y = df["Salary"]

# Categorical columns
cat_cols = ["Gender", "Education Level", "Job Title"]

# Numerical columns
num_cols = ["Age", "Years of Experience"]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ],
    remainder="passthrough"
)

# Model Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train
pipeline.fit(X_train, y_train)

# Predict
y_pred = pipeline.predict(X_test)

# Score
print("R2 Score:", r2_score(y_test, y_pred))

# Save model
joblib.dump(pipeline, "model.pkl")

print("Model saved successfully")