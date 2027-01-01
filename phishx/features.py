"""Numeric features computed from the canonical URL (see phishx.urls.canonical)."""

import math
import re
from collections import Counter

import idna

from phishx.urls import is_shared_platform, site

WORDS = (
    "login signin logon verify secure account update confirm support billing wallet recover unlock "
    "password invoice payment webmail bank auth"
).split()
# Brands that phishing pages often imitate, with the names of the sites they really use.
BRANDS = {
    "paypal": (), "google": ("youtube", "withgoogle"), "gmail": ("google",), "microsoft": ("live", "office"),
    "office365": ("microsoft", "office"), "outlook": ("live", "microsoft", "office"), "onedrive": ("live",),
    "apple": ("icloud",), "icloud": ("apple",), "amazon": ("amazonaws",), "facebook": ("fb", "meta"),
    "instagram": (), "whatsapp": (), "netflix": (), "linkedin": (), "dropbox": (), "adobe": (), "docusign": (),
    "coinbase": (), "binance": (), "metamask": (), "ledger": (), "trezor": (), "kraken": (), "robinhood": (),
    "chase": (), "wellsfargo": (), "bankofamerica": ("bofa",), "citibank": ("citi",), "hsbc": (), "barclays": (),
    "santander": (), "americanexpress": ("aexp",), "mastercard": (), "usps": (), "fedex": (), "dhl": (), "ups": (),
    "att": (), "verizon": (), "comcast": ("xfinity",), "xfinity": ("comcast",), "booking": (), "airbnb": (),
    "ebay": (), "walmart": (), "rakuten": (), "naver": (), "yahoo": (), "steam": ("steampowered", "steamcommunity"),
    "roblox": (), "spotify": (), "telegram": (), "github": (), "paytm": (), "phonepe": (), "flipkart": (),
}  # fmt: skip
# Digits, then Cyrillic and Greek letters, that look like Latin ones.
LOOKALIKE = str.maketrans("0134578аеорсухіјѕԁһɡνοα", "oleastbaeopcyxijsdhgvoa")
NAMES = [
    "host_length", "name_length", "subdomain_labels", "host_hyphens", "host_digit_share", "name_entropy",
    "longest_consonant_run", "is_ip_address", "is_punycode", "is_shared_platform", "path_length", "path_depth",
    "path_digit_share", "path_entropy", "path_percent_codes", "path_has_script_extension", "words_in_host",
    "words_in_path", "brand_in_host", "brand_in_path", "brand_lookalike",
]  # fmt: skip


def _entropy(s: str) -> float:
    return -sum(n / len(s) * math.log2(n / len(s)) for n in Counter(s).values())


def _digit_share(s: str) -> float:
    return sum(c.isdigit() for c in s) / max(1, len(s))


def one_edit_apart(a: str, b: str) -> bool:
    """One insertion, deletion, substitution or swap of neighbours."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    if len(a) == len(b):
        return a[i + 1 :] == b[i + 1 :] or (a[i : i + 2] == b[i : i + 2][::-1] and a[i + 2 :] == b[i + 2 :])
    long, short = (a, b) if len(a) > len(b) else (b, a)
    return long[i + 1 :] == short[i:]


def _skeleton(s: str) -> str:
    """Spellings that look alike share a skeleton. Here 1, i and l are one shape."""
    return s.translate(LOOKALIKE).replace("rn", "m").replace("vv", "w").replace("i", "l")


def lookalike_brand(name: str) -> str | None:
    """The brand a site name misspells, such as paypa1, arnazon or a Cyrillic letter in paypal.

    One-letter typos count only when they are the whole name. Inside longer names they are mostly
    ordinary words: "case" is not "chase". Brands under five letters give too many false hits.
    """
    if name.startswith("xn--"):
        try:
            name = idna.decode(name)
        except idna.IDNAError:
            return None
    for part in dict.fromkeys([name, *name.split("-")]):
        plain = _skeleton(part)
        for brand in BRANDS:
            if (
                len(brand) >= 5
                and part != brand
                and (
                    plain == _skeleton(brand)
                    or (part == name and part[:1] == brand[:1] and one_edit_apart(part, brand))
                )
            ):
                return brand
    return None


def extract(canonical_url: str) -> list[float]:
    host, _, path = canonical_url.partition("/")
    sub, name, suffix = site(host)
    path_lower = path.lower()
    # Tokens, not substrings: "ups" must not match "groups".
    host_tokens = set(re.split(r"[.-]", f"{sub}.{name}"))
    path_tokens = set(re.split(r"[^a-z0-9]+", path_lower))

    def imitates(tokens: set[str], text: str) -> bool:
        return any(
            name != brand and name not in owners and (brand in tokens or (len(brand) >= 6 and brand in text))
            for brand, owners in BRANDS.items()
        )

    is_ip = not suffix and bool(name)
    return [
        len(host),
        len(name),
        sub.count(".") + 1 if sub else 0,
        host.count("-"),
        _digit_share(host),
        _entropy(name) if name else 0.0,
        max((len(r) for r in re.findall(r"[bcdfghjklmnpqrstvwxz]+", name)), default=0),
        is_ip,
        "xn--" in host,
        is_shared_platform(host),
        len(path),
        canonical_url.count("/"),
        _digit_share(path),
        _entropy(path) if path else 0.0,
        len(re.findall(r"%[0-9a-fA-F]{2}", path)),
        bool(re.search(r"\.(php|html?|aspx?|jsp|cgi)$", path_lower)),
        sum(w in host for w in WORDS),
        sum(w in path_lower for w in WORDS),
        imitates(host_tokens, host),
        imitates(path_tokens, path_lower),
        lookalike_brand(name) is not None,
    ]
