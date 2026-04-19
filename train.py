import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ---------------- LOAD DATA ---------------- #
df = pd.read_csv("pima.csv")

# ---------------- CLEAN DATA ---------------- #
cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']

for col in cols:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

# Keep only required columns
df = df[['Age','BMI','Glucose','BloodPressure','Outcome']]

# Rename columns
df.rename(columns={
    'Age':'age',
    'BMI':'bmi',
    'Glucose':'glucose',
    'BloodPressure':'bp'
}, inplace=True)

# Ensure numeric
df = df.apply(pd.to_numeric, errors='coerce')

# Final NaN handling
df = df.fillna(df.median(numeric_only=True))

# Final safety
if df.isnull().sum().sum() > 0:
    df = df.dropna()

print("NaN check:\n", df.isnull().sum())

# ---------------- SPLIT ---------------- #
X = df[['age','bmi','glucose','bp']]
y = df['Outcome']

print("Class Balance:\n", y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---------------- SCALE ---------------- #
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- TRAIN MODELS ---------------- #
lr = LogisticRegression(max_iter=1000)

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    random_state=42
)

xgb = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    use_label_encoder=False,
    eval_metric='logloss'
)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)
xgb.fit(X_train, y_train)

# ---------------- SAVE ---------------- #
joblib.dump(lr, "lr_model.pkl")
joblib.dump(rf, "rf_model.pkl")
joblib.dump(xgb, "xgb_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Training completed successfully")