"""Runs the saved model through the real API."""

import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from phishx.api import MAX_BODY, app
from phishx.model import MODEL_DIR, Model


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def check(client, url):
    response = client.post("/v1/check", json={"url": url})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize(
    "url",
    [
        "google.com",
        "https://google.com/",
        "https://en.wikipedia.org/wiki/Phishing",
        "https://github.com/torvalds/linux",
        "https://www.bbc.co.uk/news",
        "https://accounts.google.com/ServiceLogin",
        "https://www.paypal.com/signin",
        "https://www.iitb.ac.in/admissions",
    ],
)
def test_well_known_pages_are_safe(client, url):
    assert check(client, url)["verdict"] == "safe"


@pytest.mark.parametrize(
    "url",
    [
        "https://paypa1.com",
        "https://secure-paypal-login-verify.com",
        "https://secure-login-bankofamerica-account-verify.xyz",
        "https://metamask-wallet.pages.dev",
        "http://paypal-verify.gov.in/login",  # no suffix is trusted blindly
        "https://secure-paypal-login-verify.com\\@www.iitb.ac.in/",
        "https://paypa1.weebly.com",
        # Harmless words in front must not hide the owner at the end of the host.
        *(f"https://{'garden.recipes.news.' * n}secure-paypal-login-verify.com/login" for n in (1, 3, 6, 11)),
        *(f"https://secure-paypal-login-verify.com/{'garden/news-archive/' * n}login" for n in (1, 3, 8)),
    ],
)
def test_imitations_are_flagged(client, url):
    assert check(client, url)["verdict"] != "safe"


def test_scheme_www_and_slash_do_not_change_the_result(client):
    results = [check(client, u) for u in ("example.com/a", "http://example.com/a/", "https://www.example.com/a?x=1")]
    assert results[0] == results[1] == results[2]


def test_reasons_are_sentences_and_html_is_not_interpreted(client):
    result = check(client, 'https://paypa1.com/"><img src=x onerror=alert(1)>')
    assert len(result["reasons"]) == 5
    assert all(r["text"] and "_" not in r["text"].split("“")[0] for r in result["reasons"])


@pytest.mark.parametrize("url", ["", "%%%", "http://[bad", "javascript:alert(1)", "a" * 5000, None, 5])
def test_bad_input_is_a_client_error(client, url):
    assert client.post("/v1/check", json={"url": url}).status_code == 422


def test_large_body_is_refused(client):
    assert client.post("/v1/check", content=b"x" * (MAX_BODY + 1)).status_code == 413
    assert client.post("/v1/check", content=iter([b"x"])).status_code == 411
    both = {"Content-Length": "10", "Transfer-Encoding": "chunked"}
    assert client.post("/v1/check", content=b"x" * 10, headers=both).status_code == 411


def test_json_edge_cases_are_client_errors(client):
    for body in ('{"url": NaN}', '{"url": "a.com/\\ud800"}', "[]", "{", ""):
        response = client.post("/v1/check", content=body, headers={"Content-Type": "application/json"})
        assert response.status_code == 422 and isinstance(response.json()["detail"], str), body


def test_page_health_and_headers(client):
    page = client.get("/")
    assert page.status_code == 200 and "script-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/healthz").json() == {"status": "ok"}
    assert (
        "access-control-allow-origin" not in client.get("/healthz", headers={"Origin": "https://evil.example"}).headers
    )


def test_parallel_requests_agree():
    model, urls = Model(), ["google.com", "https://paypa1.com", "https://metamask-wallet.pages.dev"] * 20
    expected = [model.predict(u) for u in urls]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(model.predict, urls)) == expected


@pytest.mark.parametrize("missing", ["trees.txt", "text.npz", "popularity.npz", "metadata.json"])
def test_missing_model_file_stops_start_up(tmp_path, missing):
    for name in {"trees.txt", "text.npz", "popularity.npz", "metadata.json"} - {missing}:
        shutil.copy(MODEL_DIR / name, tmp_path)
    with pytest.raises(Exception, match=r"."):
        Model(tmp_path)
