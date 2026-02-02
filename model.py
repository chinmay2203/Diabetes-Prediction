import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

df = pd.read_csv('diabetes.csv')

X = df[['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']]
y = df['Outcome']

regressor_model = DecisionTreeClassifier()
regressor_model.fit(X,y)

pickle.dump(regressor_model, open('regressor_model.pkl', 'wb'))