import argparse
import joblib
import numpy as np

from features import extract_features


def load_model(path="model.joblib"):
    bundle = joblib.load(path)
    return bundle["model"], bundle["scaler"], bundle["features"]


def explain(url: str, model, scaler, feature_names, top_k=6):
    feats = extract_features(url)
    x = np.array([[feats[f] for f in feature_names]])
    x_scaled = scaler.transform(x)

    proba_phish = model.predict_proba(x_scaled)[0, 1]
    pred_label = "PHISHING" if proba_phish >= 0.5 else "LEGITIMATE"

    contributions = model.coef_[0] * x_scaled[0]
    order = np.argsort(-np.abs(contributions))[:top_k]

    top_features = [
        {
            "feature": feature_names[i],
            "raw_value": feats[feature_names[i]],
            "contribution": float(contributions[i]),
            "direction": "phishing" if contributions[i] > 0 else "legitimate",
        }
        for i in order
    ]

    return {
        "url": url,
        "prediction": pred_label,
        "phishing_probability": float(proba_phish),
        "top_features": top_features,
    }
def print_report(result: dict):
    print(f"\nURL:        {result['url']}")
    print(f"Prediction: {result['prediction']}  "
          f"(phishing probability: {result['phishing_probability']:.1%})")
    print("\nTop contributing features:")
    for f in result["top_features"]:
        print(f"  {f['feature']:28s} value={f['raw_value']}  "
              f"contribution={f['contribution']:+.3f}  pushes toward: {f['direction']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", help="URL to classify")
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--top", type=int, default=6)
    args = ap.parse_args()

    model, scaler, feature_names = load_model(args.model)
    result = explain(args.url, model, scaler, feature_names, top_k=args.top)
    print_report(result)


if __name__ == "__main__":
    main()