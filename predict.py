import argparse
import joblib
import numpy as np

from features import extract_features


def plain_english_explanation(feature_name, direction):
    explanations = {
        "suspicious_word_count": {
            "phishing": "This link uses urgent or scary words (like 'verify', 'suspend', 'login') that scammers commonly use.",
            "legitimate": "This link doesn't use suspicious urgent words."
        },
        "has_ip_address": {
            "phishing": "This link uses a raw number address instead of a proper website name — a common scam trick.",
            "legitimate": "This link uses a proper website name, not a raw number address."
        },
        "num_hyphens": {
            "phishing": "This link has unusual dashes in its name, often used to fake a real brand's name.",
            "legitimate": "This link's name looks clean, without unusual dashes."
        },
        "suspicious_tld": {
            "phishing": "This link ends in a domain type often used by scam websites (like .tk or .xyz).",
            "legitimate": "This link ends in a common, trustworthy domain type."
        },
        "uses_https_scheme": {
            "phishing": "This link is not using a secure connection (no 'https').",
            "legitimate": "This link uses a secure connection ('https')."
        },
        "domain_length": {
            "phishing": "This website's name is unusually long, a common scam pattern.",
            "legitimate": "This website's name has a normal length."
        },
        "domain_age_days": {
            "phishing": "This website appears to be very newly created — scam sites are often brand new.",
            "legitimate": "This website appears to be reasonably established."
        },
        "ssl_valid": {
            "phishing": "This website's security certificate looks weak or invalid.",
            "legitimate": "This website has a valid security certificate."
        },
    }
    default = {
        "phishing": f"The signal '{feature_name.replace('_', ' ')}' suggests this could be a scam link.",
        "legitimate": f"The signal '{feature_name.replace('_', ' ')}' suggests this link is likely safe."
    }
    return explanations.get(feature_name, default)[direction]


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

    top_features = []
    for i in order:
        direction = "phishing" if contributions[i] > 0 else "legitimate"
        top_features.append({
            "feature": feature_names[i],
            "raw_value": feats[feature_names[i]],
            "contribution": float(contributions[i]),
            "direction": direction,
            "explanation": plain_english_explanation(feature_names[i], direction),
        })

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
        print(f"    -> {f['explanation']}")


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