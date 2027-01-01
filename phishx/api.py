"""HTTP API and web page. Run: uvicorn phishx.api:app"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from phishx.model import Model
from phishx.urls import MAX_URL_LENGTH, InvalidURL

WEB = Path(__file__).resolve().parent.parent / "web"
MAX_BODY = 8 * MAX_URL_LENGTH  # room for JSON escapes
HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = Model()  # a missing or broken model stops the start-up
    yield


app = FastAPI(title="PhishX", version="2.0.0", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.middleware("http")
async def guard(request: Request, call_next):
    """Refuse large bodies before reading them, and add security headers to every response."""
    length = request.headers.get("content-length", "")
    # A chunked body has no trustworthy length, even when Content-Length is sent as well.
    if request.method == "POST" and (not length.isdigit() or "transfer-encoding" in request.headers):
        response = JSONResponse({"detail": "Content-Length is required."}, 411)
    elif length.isdigit() and int(length) > MAX_BODY:
        response = JSONResponse({"detail": "The request is too large."}, 413)
    else:
        response = await call_next(request)
    response.headers.update(HEADERS)
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    """A fixed message. The default one repeats the input, and fails on NaN."""
    return JSONResponse({"detail": f"Send a JSON object with a url of 1 to {MAX_URL_LENGTH} characters."}, 422)


class CheckRequest(BaseModel):
    url: str = Field(min_length=1, max_length=MAX_URL_LENGTH)


class Reason(BaseModel):
    text: str
    effect: float = Field(description="Above 0 raises the score, below 0 lowers it")


class CheckResponse(BaseModel):
    checked: str = Field(description="The part of the URL the model looked at")
    verdict: str = Field(description="phishing, suspicious or safe")
    score: float = Field(description="0 to 1, for ranking. It is not the probability that the page is phishing")
    reasons: list[Reason]


@app.post("/v1/check")
def check(body: CheckRequest, request: Request) -> CheckResponse:
    try:
        return CheckResponse(**request.app.state.model.predict(body.url))
    except InvalidURL as e:
        raise HTTPException(422, str(e)) from None


@app.get("/healthz")
def health() -> dict:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
