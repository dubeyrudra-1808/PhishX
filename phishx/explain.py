"""Turn feature contributions into sentences."""

import numpy as np
from sklearn.feature_extraction import FeatureHasher

from phishx.features import lookalike_brand
from phishx.popularity import UNLISTED
from phishx.urls import site


def text_patterns(url_text: str, analyze, coef: np.ndarray, sign: float, count: int = 3) -> list[str]:
    """The character patterns that moved the text score most in the given direction."""
    tokens = sorted(set(analyze(url_text)))
    hasher = FeatureHasher(n_features=len(coef), input_type="string", alternate_sign=False)
    weight = hasher.transform([t] for t in tokens) @ coef * sign
    picked: list[str] = []
    for i in np.argsort(-weight):
        token = tokens[i].strip("^$")
        if weight[i] <= 0 or len(picked) == count:
            break
        if len(token) > 1 and not any(token in p or p in token for p in picked):
            picked.append(token)
    return picked


def describe(feature: str, value: float, host: str, patterns: list[str]) -> str:
    n = int(value)
    _, name, suffix = site(host)
    if feature == "text_score":
        return "Character patterns in the address" + (
            f", such as {', '.join(f'“{p}”' for p in patterns)}" if patterns else ""
        )
    if feature == "popularity_rank":
        if value >= UNLISTED:
            return "The site is not among the million most linked sites"
        return f"The site ranks about {round(10**value, 1 - len(str(int(10**value)))):,.0f} among the most linked sites"
    if feature == "brand_lookalike":
        return (
            f"The name looks like “{lookalike_brand(name)}” but is spelled differently"
            if n
            else "No misspelled brand name"
        )
    share = f"{value:.0%}"
    return {
        "host_length": f"The host name has {n} characters",
        "name_length": f"The site name has {n} characters",
        "subdomain_labels": f"Subdomain levels: {n}",
        "host_hyphens": f"Hyphens in the host name: {n}",
        "host_digit_share": f"Digits make up {share} of the host name",
        "name_entropy": "How random the site name looks",
        "longest_consonant_run": f"Longest run of consonants in the site name: {n}",
        "is_ip_address": "The host is a bare IP address" if n else "The host is a name, not an IP address",
        "is_punycode": "The host uses international characters" if n else "The host uses only plain characters",
        "is_shared_platform": f"Anyone can publish pages on {suffix}" if n else "Not on a shared hosting platform",
        "path_length": f"The path has {n} characters",
        "path_depth": f"Path levels: {n}",
        "path_digit_share": f"Digits make up {share} of the path",
        "path_entropy": "How random the path looks",
        "path_percent_codes": f"Encoded characters in the path: {n}",
        "path_has_script_extension": "The path ends in a page file such as .php or .html"
        if n
        else "No page file ending",
        "words_in_host": f"Words such as “login” or “verify” in the host name: {n}",
        "words_in_path": f"Words such as “login” or “verify” in the path: {n}",
        "brand_in_host": "A brand name appears in the host of a site the brand does not own"
        if n
        else "No borrowed brand in the host",
        "brand_in_path": "A brand name appears in the path of a site the brand does not own"
        if n
        else "No borrowed brand in the path",
    }[feature]
