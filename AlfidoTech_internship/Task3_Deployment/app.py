from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route("/")
def home():
    return "ML Model API Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    return jsonify({
        "prediction": "Sample Prediction",
        "received_data": data
    })

if __name__ == "__main__":
    app.run(debug=True)