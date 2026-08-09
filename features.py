import re
import math
import hashlib
from urllib.parse import urlparse

SUSPICIOUS_WORDS = [
    "login", "verify", "secure", "account", "update", "bank", "confirm",
    "signin", "sign-in", "ebayisapi", "paypal", "webscr", "password",
    "billing", "suspend", "urgent", "click", "limited", "security",
    "alert", "recover", "unlock", "wallet",
]

SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "link",
    "gdn", "loan", "men", "date", "review", "country", "kim", "science",
}

IP_PATTERN = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")
FEATURE_NAMES = [
    "url_length", "domain_length", "path_length", "num_dots", "num_hyphens",
    "num_underscores", "num_slashes", "num_digits", "num_at_symbols",
    "num_percent", "num_query_params", "num_subdomains", "has_ip_address",
    "has_port", "https_token_in_domain", "digit_ratio", "domain_entropy",
    "suspicious_word_count", "suspicious_tld", "uses_https_scheme",
    "domain_age_days", "ssl_valid", "ssl_issuer_trusted",
    "domain_registration_days",
]


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)


def lexical_features(url: str) -> dict:
    if "://" not in url:
        url = "http://" + url

    parsed = urlparse(url)
    domain = parsed.netloc.split("@")[-1].split(":")[0]
    path = parsed.path or ""
    query = parsed.query or ""

    labels = [p for p in domain.split(".") if p]
    tld = labels[-1].lower() if labels else ""
    num_subdomains = max(len(labels) - 2, 0)

    return {
        "url_length": len(url),
        "domain_length": len(domain),
        "path_length": len(path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_digits": sum(c.isdigit() for c in url),
        "num_at_symbols": url.count("@"),
        "num_percent": url.count("%"),
        "num_query_params": query.count("=") if query else 0,
        "num_subdomains": num_subdomains,
        "has_ip_address": int(bool(IP_PATTERN.match(domain))),
        "has_port": int(parsed.port is not None),
        "https_token_in_domain": int("https" in domain.lower()),
        "digit_ratio": (sum(c.isdigit() for c in url) / len(url)) if url else 0.0,
        "domain_entropy": _shannon_entropy(domain),
        "suspicious_word_count": sum(
            1 for w in SUSPICIOUS_WORDS if w in url.lower()
        ),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "uses_https_scheme": int(parsed.scheme == "https"),
    }, domain
def mock_whois_ssl(domain: str) -> dict:
    h = int(hashlib.sha256(domain.encode()).hexdigest(), 16)

    r1 = (h % 1000) / 1000
    r2 = ((h // 1000) % 1000) / 1000
    r3 = ((h // 1_000_000) % 1000) / 1000

    sketchy = any(w in domain.lower() for w in SUSPICIOUS_WORDS) or bool(
        IP_PATTERN.match(domain)
    )
    bias = 0.35 if sketchy else 0.0

    domain_age_days = int(max(0, (r1 - bias)) * 4000)
    domain_registration_days = int(max(0, (r2 - bias)) * 3650)
    ssl_valid = int(r3 > (0.15 + bias))
    ssl_issuer_trusted = int(ssl_valid and (r2 > (0.2 + bias)))

    return {
        "domain_age_days": domain_age_days,
        "ssl_valid": ssl_valid,
        "ssl_issuer_trusted": ssl_issuer_trusted,
        "domain_registration_days": domain_registration_days,
    }


def extract_features(url: str) -> dict:
    lex, domain = lexical_features(url)
    mock = mock_whois_ssl(domain)
    feats = {**lex, **mock}
    return {name: feats[name] for name in FEATURE_NAMES}