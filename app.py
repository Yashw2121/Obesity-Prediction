from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load the model and label encoders
model = joblib.load('obesity_model1.pkl')
label_encoders = joblib.load('label_encoders.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get data from the form
    data = {
        'Age': float(request.form['age']),
        'Gender': request.form['gender'],
        'Height': float(request.form['height']),
        'Weight': float(request.form['weight']),
        'family_history': request.form['family_history'],
        'FAVC': request.form['favc'],
        'FCVC': float(request.form['fcvc']),
        'NCP': int(request.form['ncp'])
    }

    # Convert categorical data using label encoders
    for col in ['Gender', 'family_history', 'FAVC']:
        data[col] = label_encoders[col].transform([data[col]])[0]

    # Create a DataFrame
    df = pd.DataFrame([data])

    # Make prediction
    prediction = model.predict(df)
    return render_template('result.html', prediction=prediction[0])

if __name__ == '__main__':
    app.run(debug=True)