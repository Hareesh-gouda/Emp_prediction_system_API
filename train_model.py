import pandas as pd
from pymongo import MongoClient
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import joblib

# MongoDB Connection
client = MongoClient("")
db = client["Org_db"]
collection = db["emp_data"]

# Fetch Data
data = list(collection.find({}, {"_id": 0}))
df = pd.DataFrame(data)

# Split features and target
X = df.drop("is_promoted", axis=1)
y = df["is_promoted"]

categorical_cols = ["department", "education", "gender", "recruitment_channel"]
numeric_cols = ["previous_year_rating"]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown='ignore'), categorical_cols),
        ("num", "passthrough", numeric_cols)
    ]
)

# Pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier())
])

# Train
model.fit(X, y)

# Save Model
joblib.dump(model, "promotion_model.pkl")

print("Model trained and saved successfully!")
