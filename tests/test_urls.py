import time

import pytest

from phishx.urls import MAX_URL_LENGTH, InvalidURL, canonical, is_shared_platform, parse, registered_domain


@pytest.mark.parametrize(
    "raw",
    [
        "google.com",
        "http://google.com",
        "https://google.com/",
        "HTTPS://WWW.Google.com",
        "https://google.com/?q=1#x",
        "https:google.com",
        "https:\\\\google.com",
        " https://goo\ngle.com. ",
        "https://a:b@google.com:443/",
    ],
)
def test_spellings_of_one_site_are_identical(raw):
    assert canonical(parse(raw)) == "google.com"


@pytest.mark.parametrize(
    "raw, host",
    [
        ("https://evil.com\\@trusted.ac.in/login", "evil.com"),
        ("https://trusted.ac.in@evil.com/login", "evil.com"),
        ("http://0x7f.1/", "127.0.0.1"),
        ("http://2130706433/", "127.0.0.1"),
        ("http://[::1]:80/login", "[::1]"),
        ("https://p\u0430ypal.com", "xn--pypal-4ve.com"),  # Cyrillic a
        ("https://\uff47oogle.com", "google.com"),  # full-width g
    ],
)
def test_host_matches_what_a_browser_opens(raw, host):
    assert parse(raw).host == host


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "%%%",
        "hello",
        "http://[bad",
        "javascript:alert(1)",
        "ftp://a.com",
        "http://a..com",
        "http://1.2.3.999",
        "http://1.2.3.09",
        "http://-1.1",
        "http://0x-1.1",
        "http://1_0.1",
        "a.com/\ud800",
        "http://a.com:99999",
        "http://a b.com",
        "http://<b>.com",
        "a.com/" + "a" * MAX_URL_LENGTH,
    ],
)
def test_invalid_input_is_rejected(raw):
    with pytest.raises(InvalidURL):
        parse(raw)


def test_path_case_is_kept_and_email_is_masked():
    assert canonical(parse("https://a.com/Login/jane.doe@corp.example/x/")) == "a.com/Login/user@example.com/x"


def test_shared_platform_customers_are_separate_sites():
    assert registered_domain("x.foo.pages.dev") == "foo.pages.dev"
    assert registered_domain("shop.weebly.com") == "shop.weebly.com"
    assert registered_domain("a.b.example.co.uk") == "example.co.uk"
    assert registered_domain("10.0.0.1") == "10.0.0.1"


def test_shared_platforms_are_recognised():
    assert is_shared_platform("a.github.io") and is_shared_platform("a.wordpress.com")
    assert not is_shared_platform("example.co.uk") and not is_shared_platform("[::1]")


def test_long_input_is_fast():
    start = time.perf_counter()
    canonical(parse("a.com/" + "a" * (MAX_URL_LENGTH - 6)))
    assert time.perf_counter() - start < 0.2
