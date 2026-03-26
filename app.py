from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open('Car_Price_RF_Model.pkl', 'rb'))

# 👇 ADD THESE (use your actual values from training)
MAE = 25000
MSE = 1500000000
R2 = 0.85

# Feature importance (Random Forest)
feature_names = ["Year", "KM Driven", "Fuel", "Seller", "Transmission", "Owner"]

try:
    importances = model.feature_importances_
    importance_data = list(zip(feature_names, importances))
except:
    importance_data = []

@app.route('/')
def home():
    return render_template('index.html',
                           mae=MAE,
                           mse=MSE,
                           r2=R2,
                           importance_data=importance_data)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        year = int(request.form['year'])
        km_driven = int(request.form['km_driven'])
        fuel = int(request.form['fuel'])
        seller_type = int(request.form['seller_type'])
        transmission = int(request.form['transmission'])
        owner = int(request.form['owner'])

        features = np.array([[year, km_driven, fuel, seller_type, transmission, owner]])
        prediction = model.predict(features)[0]

        return render_template('index.html',
                               prediction_text=f"₹ {round(prediction,2)}",
                               mae=MAE,
                               mse=MSE,
                               r2=R2,
                               importance_data=importance_data)

    except:
        return render_template('index.html',
                               prediction_text="Invalid Input",
                               mae=MAE,
                               mse=MSE,
                               r2=R2,
                               importance_data=importance_data)

if __name__ == "__main__":
    app.run(debug=True)