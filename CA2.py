import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler

df = pd.read_csv("cleaned_aqi_dataset.csv")
df['last_update'] = pd.to_datetime(df['last_update'], errors='coerce')

print("Original data shape:", df.shape)
index_cols = [
    'country', 'state', 'city', 'station',
    'last_update', 'latitude', 'longitude', 'AQI'
]

df_wide = df.pivot_table(
    index=index_cols,
    columns='pollutant_id',
    values='pollutant_avg',
    aggfunc='mean'
).reset_index()

print("Wide data shape:", df_wide.shape)
print("Columns:", df_wide.columns.tolist())

features = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']
features = [f for f in features if f in df_wide.columns]

X = df_wide[features].apply(pd.to_numeric, errors='coerce')
X = X.fillna(X.mean())

y_reg = df_wide['AQI']

print("Features used:", features)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_reg, test_size=0.25,
)

rf_reg = RandomForestRegressor(
    n_estimators=200,

)

rf_reg.fit(X_train, y_train)
y_pred = rf_reg.predict(X_test)

print("\n--- REGRESSION RESULTS ---")
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

importances = rf_reg.feature_importances_

plt.figure(figsize=(8,5))
plt.bar(features, importances)
plt.xlabel("Importance")
plt.title("Pollutant Impact on AQI")
plt.show()


def aqi_category(aqi):
    if aqi <= 50:
        return 'Good'
    elif aqi <= 100:
        return 'Satisfactory'
    elif aqi <= 200:
        return 'Moderate'
    elif aqi <= 300:
        return 'Poor'
    elif aqi <= 400:
        return 'Very Poor'
    else:
        return 'Severe'

df_wide['AQI_Category'] = df_wide['AQI'].apply(aqi_category)


le = LabelEncoder()
y_clf = le.fit_transform(df_wide['AQI_Category'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y_clf, test_size=0.25,
)

rf_clf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_clf.fit(X_train, y_train)
y_pred = rf_clf.predict(X_test)

print("\n--- CLASSIFICATION RESULTS ---")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le.classes_))

