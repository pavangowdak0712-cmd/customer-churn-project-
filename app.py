from flask import Flask, render_template, request, redirect, url_for
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("churn_model.pkl", "rb"))

# Simple login credentials
EMAIL = "admin@gmail.com"
PASSWORD = "1234"


@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        if email == EMAIL and password == PASSWORD:
            return redirect(url_for("home"))
        else:
            return render_template("login.html", error="Invalid login details")

    return render_template("login.html")


@app.route("/home")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        tenure = float(request.form["tenure"])
        monthly = float(request.form["monthly_charges"])
        total = float(request.form["total_charges"])
        contract = int(request.form["contract"])

        features = np.array([[tenure, monthly, total, contract]])

        prediction = model.predict(features)

        if prediction[0] == 1:
            result = "Customer is likely to CHURN ❌"
        else:
            result = "Customer will NOT churn ✅"

        return render_template("index.html", prediction_text=result)
    except (ValueError, KeyError):
        return render_template("index.html", prediction_text="Error: Invalid input data")


if __name__ == "__main__":
    app.run(debug=True)