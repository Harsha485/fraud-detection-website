from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    fraud_prob = 0
    transaction = None

    if request.method == "POST":
        try:
            # Generate realistic input (30 features)
            input_data = np.random.normal(0, 1, 30)
            input_array = input_data.reshape(1, -1)

            prediction = model.predict(input_array)
            probability = model.predict_proba(input_array)

            fraud_prob = float(probability[0][1] * 100)

            if prediction[0] == 0:
                result = "✅ Normal Transaction"
            else:
                result = "🚨 Fraud Transaction"

            # Show values
            transaction = {f"Feature {i}": round(val, 3) for i, val in enumerate(input_data)}

        except Exception as e:
            result = f"❌ Error: {str(e)}"

    return render_template(
        "index.html",
        result=result,
        fraud_prob=fraud_prob,
        transaction=transaction
    )

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)