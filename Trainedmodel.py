import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("diabetes_dataset.csv")
new_data = df.drop(columns=['Pregnancies', 'HbA1c', 'WaistCircumference', 'HipCircumference', 'WHR',
                   'DietType', 'MedicationUse', 'LDL', 'HDL', 'Triglycerides', 'FamilyHistory', 'Hypertension'])
X = new_data.drop(columns=['Outcome'])
y = new_data['Outcome']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Save the model
joblib.dump(model, 'logistic_regression_model.joblib')
joblib.dump(scaler, 'diabetes_scaler.joblib')
