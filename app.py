from flask import Flask, request, jsonify, render_template
from predict import load_model, explain

app = Flask(__name__)

model, scaler, feature_names = load_model("model.joblib")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/check", methods=["POST"])
def check():
    data = request.get_json()
    url = data.get("url", "")

    if not url:
        return jsonify({"error": "No URL provided"}), 400

    result = explain(url, model, scaler, feature_names, top_k=6)
    return jsonify(result)
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)