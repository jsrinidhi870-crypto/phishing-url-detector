import argparse
import random
import string
import csv

from features import extract_features, FEATURE_NAMES

LEGIT_BRANDS = [
    "wikipedia", "github", "nytimes", "spotify", "bbc", "amazon", "stripe",
    "notion", "dropbox", "airbnb", "reddit", "medium", "steam", "slack",
    "figma", "canva", "coursera", "shopify", "trello", "zoom",
]
LEGIT_TLDS = ["com", "org", "net", "io", "co", "edu"]

PHISH_BRANDS = [
    "paypal", "amazon", "apple", "netflix", "bankofamerica", "wellsfargo",
    "chase", "microsoft", "office365", "instagram", "facebook", "coinbase",
    "irs", "usps", "dhl", "americanexpress",
]
PHISH_TLDS = ["tk", "ml", "ga", "cf", "xyz", "top", "click", "gq", "info", "site"]

SUSPICIOUS_WORDS = [
    "login", "verify", "secure", "account", "update", "confirm",
    "signin", "webscr", "password", "billing", "suspend", "alert",
    "recover", "unlock", "wallet",
]


def _rand_token(n=None):
    n = n or random.randint(4, 10)
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=n))
def make_legit_url() -> str:
    brand = random.choice(LEGIT_BRANDS)
    tld = random.choice(LEGIT_TLDS)
    path_depth = random.randint(0, 3)
    path = "/".join(_rand_token(random.randint(3, 8)) for _ in range(path_depth))
    scheme = "https"
    sub = random.choice(["", "www.", "docs.", "app.", "blog."])
    url = f"{scheme}://{sub}{brand}.{tld}"
    if path:
        url += "/" + path
    if random.random() < 0.2:
        url += f"?id={random.randint(1, 99999)}"
    return url


def make_phish_url() -> str:
    brand = random.choice(PHISH_BRANDS)
    tld = random.choice(PHISH_TLDS)
    style = random.random()

    if style < 0.3:
        host = ".".join(str(random.randint(1, 254)) for _ in range(4))
    elif style < 0.6:
        host = f"{brand}-{random.choice(SUSPICIOUS_WORDS)}.{_rand_token(6)}.{tld}"
    else:
        host = f"{brand}-{random.choice(SUSPICIOUS_WORDS)}-{_rand_token(5)}.{tld}"

    scheme = random.choice(["http", "https"])
    path_tokens = [random.choice(SUSPICIOUS_WORDS), _rand_token(8)]
    path = "/".join(path_tokens)
    url = f"{scheme}://{host}/{path}"
    if random.random() < 0.5:
        url += f"?user={_rand_token(6)}&session={_rand_token(10)}"
    return url


def build_dataset(n: int):
    rows = []
    half = n // 2
    for _ in range(half):
        url = make_legit_url()
        feats = extract_features(url)
        rows.append((url, 0, feats))
    for _ in range(n - half):
        url = make_phish_url()
        feats = extract_features(url)
        rows.append((url, 1, feats))
    random.shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="number of URLs")
    ap.add_argument("--out", default="dataset.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    rows = build_dataset(args.n)

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["url", "label"] + FEATURE_NAMES)
        for url, label, feats in rows:
            writer.writerow([url, label] + [feats[k] for k in FEATURE_NAMES])

    n_phish = sum(r[1] for r in rows)
    print(f"Wrote {len(rows)} rows to {args.out} "
          f"({n_phish} phishing / {len(rows) - n_phish} legit)")


if __name__ == "__main__":
    main()