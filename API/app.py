from flask import Flask, jsonify, request
import numpy as np
from joblib import load
from formatter import split_format
import json

Model = load(r"R:\Spam Detection Model\API\Spam_Detector.pkl")

app = Flask(__name__)

@app.route("/")
def intro():
    return jsonify({"API" : "Spam Detector API", "Version" : "v2"})

@app.route("/predict", methods=['POST'])
def predict():
    data = request.get_json()

    msg = data['msg']

    print(msg)

    data = split_format(msg)

    print(data)

    prediction = Model.predict(data)

    print(f"prediction : {prediction}")


    predicted_list = prediction.tolist() # The .tolist() method is efficient and handles nested arrays

    # response = {}
    # for i in range(len(msg)):
    #     response[msg[i]] = predicted_list[i]
    

    return jsonify({
        "prediction" : predicted_list
    })

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=67)