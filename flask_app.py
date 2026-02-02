# app.py
from flask import Flask, render_template, request
from model import regressor_model

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def dibities_view():
    if request.method == 'GET':
        return render_template("dibities.html")
    elif request.method == 'POST':
        Pregnancies = float(request.form["Pregnancies"])
        Glucose = float(request.form["Glucose"])
        BloodPressure = float(request.form["BloodPressure"])
        SkinThickness = float(request.form["SkinThickness"])
        Insulin = float(request.form["Insulin"])
        BMI = float(request.form["BMI"])
        DiabetesPedigreeFunction = float(request.form["DiabetesPedigreeFunction"])
        Age = float(request.form["Age"])
        op_array = regressor_model.predict([[Pregnancies, Glucose, BloodPressure,SkinThickness,Insulin, BMI, DiabetesPedigreeFunction,Age]])
        y_pred = round(op_array[0], 2)
        return render_template("output.html", predicted_dibities=y_pred)

if __name__ == '__main__':
    app.run(debug=True)