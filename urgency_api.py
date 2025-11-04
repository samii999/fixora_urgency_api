from flask import Flask, request, jsonify
import joblib
from sentence_transformers import SentenceTransformer
import os

app = Flask(__name__)

MODEL_DIR = "Urgency_Detection"
classifier = joblib.load(os.path.join(MODEL_DIR, "classifier.joblib"))
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
with open(os.path.join(MODEL_DIR, "embedding_model_name.txt")) as f:
    model_name = f.read().strip()
embedder = SentenceTransformer(model_name)

@app.route("/predict_urgency", methods=["POST"])
def predict_urgency():
    text = request.get_json(silent=True).get("text","")
    emb = embedder.encode([text])
    pred = classifier.predict(emb)
    label = label_encoder.inverse_transform(pred)[0]
    return jsonify({"urgency": label})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
