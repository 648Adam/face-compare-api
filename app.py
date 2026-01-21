from flask import Flask, request, jsonify
from flask_cors import CORS
import face_recognition
import requests
from io import BytesIO
from PIL import Image
import numpy as np
import os

app = Flask(__name__)
CORS(app)

@app.route("/compare", methods=["POST"])
def compare_faces():
    try:
        data = request.get_json()

        request_url = data.get("request_url")
        taken_url = data.get("taken_url")
        return_url = data.get("return_url")

        if not all([request_url, taken_url, return_url]):
            return jsonify({"error": "Missing one or more image URLs"}), 400

        # Download images
        req_img = Image.open(BytesIO(requests.get(request_url).content))
        taken_img = Image.open(BytesIO(requests.get(taken_url).content))
        return_img = Image.open(BytesIO(requests.get(return_url).content))

        # Convert to numpy arrays
        req_array = np.array(req_img)
        taken_array = np.array(taken_img)
        return_array = np.array(return_img)

        # Compute face encodings
        req_enc_list = face_recognition.face_encodings(req_array)
        taken_enc_list = face_recognition.face_encodings(taken_array)
        return_enc_list = face_recognition.face_encodings(return_array)

        if not req_enc_list or not taken_enc_list or not return_enc_list:
            return jsonify({"error": "Face not detected in one or more images"}), 400

        req_enc = req_enc_list[0]
        taken_enc = taken_enc_list[0]
        return_enc = return_enc_list[0]

        # Compute distances
        distance_request_taken = float(face_recognition.face_distance([req_enc], taken_enc)[0])
        distance_request_return = float(face_recognition.face_distance([req_enc], return_enc)[0])

        threshold = 0.65
        is_match = distance_request_taken < threshold and distance_request_return < threshold

        return jsonify({
            "distance_request_taken": distance_request_taken,
            "distance_request_return": distance_request_return,
            "match": is_match
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
