"""Parse URLs the way browsers do, and reduce them to the form the model sees.

Training and serving both call `parse` and `canonical`, so they cannot drift apart.
"""

import ipaddress
import re
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import unquote

import idna
import tldextract

MAX_URL_LENGTH = 4096
EMAIL = re.compile(r"[A-Za-z0-9._+-]{1,64}(?:@|%40)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", re.I)
HOST_LABEL = re.compile(r"[a-z0-9_]([a-z0-9_-]{0,61}[a-z0-9_])?")
# The suffix list bundled with tldextract: no network access. Private suffixes make each
# customer of a shared platform (user.pages.dev) its own site.
# Hosting platforms the suffix list does not mark as shared.
EXTRA_PLATFORMS = ("weebly.com", "weeblysite.com", "wordpress.com", "gitbook.io", "surge.sh")
_suffixes = lru_cache(100_000)(
    tldextract.TLDExtract(
        suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True, extra_suffixes=EXTRA_PLATFORMS
    )
)


class InvalidURL(ValueError):
    """The input is not a public http(s) URL."""


@dataclass(frozen=True)
class URL:
    scheme: str  # "" when the input had none
    userinfo: str
    host: str  # lowercase ASCII, punycode for international names
    port: int | None
    path: str
    query: str


def _ipv4(host: str) -> str | None:
    """Browsers accept 0x7f.1 and 2130706433 as IPv4. Return dotted form, or None if not numeric."""
    parts = host.split(".")
    if not re.fullmatch(r"[0-9]+|0x[0-9a-f]*", parts[-1]):
        return None
    if not all(re.fullmatch(r"[0-9]+|0x[0-9a-f]*", p) for p in parts):
        raise InvalidURL("The IP address is not valid.")
    try:
        nums = [
            int(p[2:] or "0", 16) if p.startswith("0x") else int(p, 8 if len(p) > 1 and p[0] == "0" else 10)
            for p in parts
        ]
    except ValueError:
        raise InvalidURL("The IP address is not valid.") from None
    if len(nums) > 4 or any(n > 255 for n in nums[:-1]) or nums[-1] >= 256 ** (5 - len(nums)):
        raise InvalidURL("The IP address is not valid.")
    return str(ipaddress.IPv4Address(sum(n << (8 * (3 - i)) for i, n in enumerate(nums[:-1])) + nums[-1]))


def _host(raw: str) -> str:
    host = unquote(raw)
    try:
        host = host.lower() if host.isascii() else idna.encode(host, uts46=True).decode()
    except idna.IDNAError:
        raise InvalidURL("The host name is not valid.") from None
    host = host.removesuffix(".")
    if ip := _ipv4(host):
        return ip
    if "." not in host or len(host) > 253 or not all(HOST_LABEL.fullmatch(p) for p in host.split(".")):
        raise InvalidURL("The host name is not valid.")
    return host


def parse(raw: str) -> URL:
    if len(raw) > MAX_URL_LENGTH:
        raise InvalidURL(f"The URL is longer than {MAX_URL_LENGTH} characters.")
    if re.search(r"[\ud800-\udfff]", raw):
        raise InvalidURL("The URL contains characters that are not text.")
    s = re.sub(r"[\t\r\n]", "", raw.strip("".join(map(chr, range(33)))))
    scheme = ""
    if m := re.match(r"(https?):[/\\]*", s, re.I):
        scheme, s = m[1].lower(), s[m.end() :]
    elif re.match(r"[a-z][a-z0-9+.-]*://", s, re.I):
        raise InvalidURL("Only http and https URLs are supported.")
    else:
        s = re.sub(r"^[/\\]{2}", "", s)
    authority = re.match(r"[^/\\?#]*", s)[0]
    rest = s[len(authority) :].partition("#")[0]
    userinfo, _, hostport = authority.rpartition("@")
    m = re.fullmatch(r"(\[[0-9a-f:.]+\]|[^:\[\]]+)(?::([0-9]{0,5}))?", hostport, re.I)
    if not m or (m[2] and int(m[2]) > 65535):
        raise InvalidURL("The host or port is not valid.")
    if m[1].startswith("["):
        try:
            host = f"[{ipaddress.IPv6Address(m[1][1:-1])}]"
        except ValueError:
            raise InvalidURL("The IP address is not valid.") from None
    else:
        host = _host(m[1])
    path, _, query = rest.partition("?")
    return URL(scheme, userinfo, host, int(m[2]) if m[2] else None, path.replace("\\", "/"), query)


def canonical(url: URL) -> str:
    """Host and path only, the sole model input.

    Scheme, `www.`, query and trailing slash are dropped: in the training data they reveal how each
    class was collected, not whether a page is phishing. Email addresses are masked for privacy.
    """
    return (url.host.removeprefix("www.") + EMAIL.sub("user@example.com", url.path)).rstrip("/")


def site(host: str) -> tuple[str, str, str]:
    """(subdomain, name, suffix). On shared platforms the suffix is the platform, such as pages.dev."""
    if host.startswith("[") or host.replace(".", "").isdigit():
        return "", host, ""
    e = _suffixes(host)
    return e.subdomain, e.domain, e.suffix


def is_shared_platform(host: str) -> bool:
    if host.startswith("["):
        return False
    e = _suffixes(host)
    return e.is_private or e.suffix in EXTRA_PLATFORMS


def registered_domain(host: str) -> str:
    _, name, suffix = site(host)
    return f"{name}.{suffix}" if name and suffix else host
