import math

import pytest

from phishx.features import NAMES, extract, lookalike_brand, one_edit_apart


def feature(url, name):
    return extract(url)[NAMES.index(name)]


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ("paypal", "paypal", False),
        ("paypa", "paypal", True),
        ("xpaypal", "paypal", True),
        ("paypel", "paypal", True),
        ("payapl", "paypal", True),
        ("pyapl", "paypal", False),
        ("", "a", True),
    ],
)
def test_one_edit_apart(a, b, expected):
    assert one_edit_apart(a, b) is expected
    assert one_edit_apart(b, a) is expected


@pytest.mark.parametrize(
    "name, brand",
    [
        ("paypa1", "paypal"),
        ("arnazon", "amazon"),
        ("secure-netfl1x", "netflix"),
        ("xn--pypal-4ve", "paypal"),
        ("cloud", None),
        ("car-finance", None),
        ("", None),
        ("paypal", None),
        ("example", None),
    ],
)
def test_lookalike_brand(name, brand):
    assert lookalike_brand(name) == brand


def test_brand_counts_only_away_from_its_own_site():
    assert feature("paypal.com/signin", "brand_in_host") == 0
    assert feature("paypal.com.evil.example/signin", "brand_in_host") == 1
    assert feature("login.live.com/outlook", "brand_in_path") == 0
    assert feature("groups.example.com", "brand_in_host") == 0  # contains "ups"


@pytest.mark.parametrize("url", ["a.com", "1.2.3.4/x", "[::1]/login", "co.uk", "x.pages.dev/a%20b.php"])
def test_every_feature_is_a_finite_number(url):
    values = extract(url)
    assert len(values) == len(NAMES)
    assert all(math.isfinite(v) for v in values)
