"""
Flask Web Application for Real-Time House Price Prediction
"""
import json
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

MODEL_PATH = os.path.join("models", "best_model.joblib")
META_PATH = os.path.join("models", "model_meta.json")

model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
model_meta = {}
if os.path.exists(META_PATH):
    with open(META_PATH, "r") as f:
        model_meta = json.load(f)


def build_feature_row(payload: dict) -> pd.DataFrame:
    area_sqft = float(payload["area_sqft"])
    bedrooms = int(payload["bedrooms"])
    bathrooms = float(payload["bathrooms"])
    stories = int(payload["stories"])
    parking_spaces = int(payload["parking_spaces"])
    year_built = int(payload["year_built"])
    location_tier = str(payload["location_tier"])
    furnishing_status = str(payload["furnishing_status"])
    has_amenities = int(payload.get("has_amenities", 0))
    distance_to_transit_km = float(payload["distance_to_transit_km"])

    house_age = 2026 - year_built
    area_per_bedroom = round(area_sqft / max(bedrooms, 1), 1)
    total_rooms = bedrooms + bathrooms

    return pd.DataFrame([{
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "parking_spaces": parking_spaces,
        "location_tier": location_tier,
        "furnishing_status": furnishing_status,
        "has_amenities": has_amenities,
        "distance_to_transit_km": distance_to_transit_km,
        "house_age": house_age,
        "area_per_bedroom": area_per_bedroom,
        "total_rooms": total_rooms,
    }])


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", meta=model_meta)


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not trained. Run python train_model.py first."}), 500
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        features = build_feature_row(data)
        pred_price = float(model.predict(features)[0])
        return jsonify({
            "predicted_price_usd": round(pred_price, 2),
            "formatted_price": f"{pred_price:,.0f}",
            "model_used": model_meta.get("best_model", "Gradient Boosting"),
        })
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
