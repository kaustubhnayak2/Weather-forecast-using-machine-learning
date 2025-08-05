# weather_forecasting.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Sample dataset (replace with real weather dataset if available)
df = pd.read_csv("https://raw.githubusercontent.com/jbrownlee/Datasets/master/weatherAUS.csv")
df = df.dropna(subset=['RainTomorrow'])

# Encode categorical values
df['RainTomorrow'] = df['RainTomorrow'].map({'Yes': 1, 'No': 0})
df = df.drop(['Date', 'Location', 'WindGustDir', 'WindDir9am', 'WindDir3pm'], axis=1)
df = df.dropna()

# Features and labels
X = df.drop('RainTomorrow', axis=1)
y = df['RainTomorrow']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
