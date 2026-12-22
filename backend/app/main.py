"""Stateless API: one photo in, one dish and two other guesses out. Nothing is stored."""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.formparsers import MultiPartParser

from backend.app import settings
from backend.app.images import BadImage, read_image
from src import nutrition
from src.recognize import FakeRecognizer, Recognizer

log = logging.getLogger("food-api")
SOURCES = {"fndds": "USDA FoodData Central", "ciqual": "ANSES-CIQUAL 2020", "cnf": "Health Canada", "mext": "MEXT Japan"}

# Starlette writes uploads above 1 MB to a temporary file. This limit is raised above the
# maximum request size, so a user's photo never touches the disk.
MultiPartParser.spool_max_size = settings.MAX_BYTES * 2


def load_recognizer() -> Recognizer | FakeRecognizer:
    """The ONNX model at settings.MODEL_PATH, or the fake model when asked for explicitly (FOOD_RECOGNIZER=fake)."""
    if settings.RECOGNIZER == "fake":
        log.warning("FAKE model active: results are not model predictions.")
        return FakeRecognizer()
    return Recognizer(settings.MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and nutrition table once at startup; `hits` records request times per address."""
    app.state.model = load_recognizer()
    app.state.foods = nutrition.load_foods()
    app.state.hits = defaultdict(deque)
    yield


app = FastAPI(title="Food calorie estimator", version="0.2.0", lifespan=lifespan)


def error(status: int, code: str, message: str) -> JSONResponse:
    """An error response with the same shape on every endpoint: {"error": {"code", "message"}}."""
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


@app.middleware("http")
async def guard(request: Request, call_next):
    """Reject bodies that are too large before reading them, and rate-limit per address."""
    if request.method == "POST" and request.url.path == "/api/analyze":
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return error(411, "length_required", "The upload size is unknown.")
        if int(length) > settings.MAX_BYTES + 64 * 1024:
            return error(413, "too_large", settings.TOO_LARGE)
        now, hits = time.monotonic(), request.app.state.hits
        for key in [k for k, v in hits.items() if v and now - v[-1] > 60]:
            del hits[key]
        # Behind a proxy (Hugging Face) this is the visitor's address only when uvicorn runs with
        # --proxy-headers --forwarded-allow-ips="*" (see backend/Dockerfile); without it everyone shares one quota.
        mine = hits[request.client.host if request.client else "?"]
        while mine and now - mine[0] > 60:
            mine.popleft()
        if len(mine) >= settings.RATE_LIMIT:
            return error(429, "rate_limited", "Too many requests. Try again in a moment.")
        mine.append(now)
    return await call_next(request)


# Added last so it wraps guard: error responses carry CORS headers too.
app.add_middleware(
    CORSMiddleware, allow_origins=settings.ALLOWED_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"]
)


@app.exception_handler(BadImage)
async def bad_image(_: Request, exc: BadImage) -> JSONResponse:
    """An image rejected by read_image becomes an ordinary error response (415, 413, or 422)."""
    return error(exc.status, exc.code, exc.message)


@app.exception_handler(RequestValidationError)
async def bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    """A request without the `image` file (wrong field name, empty body) gets the same error shape as the rest."""
    return error(422, "missing_image", "Send one photo in the form field 'image'.")


def versions(app: FastAPI) -> dict:
    """Versions of the model, dataset, and nutrition table serving this request."""
    m = app.state.model
    return {"model": m.version, "mode": m.kind, "dataset": settings.DATASET_VERSION,
            "nutrition": settings.NUTRITION_VERSION}


def to_item(top: list[tuple[str, float]], foods: dict, threshold: float) -> dict:
    """One photo = one dish. Below the threshold it is still sent, marked unsure, with the top three guesses."""
    cls, score = top[0]
    est = nutrition.estimate(foods[cls])
    return {
        "class_id": cls, "name": foods[cls].name, "confidence": round(score, 4),
        "uncertain": score < threshold,
        "alternatives": [{"class_id": c, "name": foods[c].name, "confidence": round(s, 4)} for c, s in top],
        "estimate": {k: round(v, 1) for k, v in est.items()} if est else None,
    }


def to_food(f: nutrition.Food) -> dict:
    """One dish for /api/foods: values per 100 g, the usual portion, and a traceable source."""
    m = f.meta
    source = SOURCES[m["source"]]
    if m["source"] == "ciqual":  # the CIQUAL site has no link per entry, so its code is shown too
        source += f", code {m['source_code']}"
    portion_from, _, portion_url = m["portion_source"].rpartition(": ")
    return {
        "class_id": f.cls, "name": f.name, "per_100g": f.per_100g, "portion_g": f.portion_g, "method": m["method"],
        "nutrition": {"entry": m["source_name"], "source": source, "links": re.findall(r"https?://[^\s;]+", m["source_page"])},
        # Only filled when the portion weight is borrowed from another, similar entry.
        "portion_from": {"entry": portion_from, "link": portion_url} if m["portion_method"] == "analog" else None,
    }


@app.post("/api/analyze")
async def analyze(request: Request, image: UploadFile) -> dict:
    """Recognize one photo (JPEG, PNG, WebP, up to 8 MB): the dish, the top three guesses, and a nutrition estimate."""
    data = await image.read()
    state = request.app.state

    def work() -> tuple[tuple[int, int], list[tuple[str, float]]]:
        """Decode and recognize in a worker thread, so the server keeps serving other requests."""
        img, size = read_image(data)
        return size, state.model.top(img)

    size, top = await run_in_threadpool(work)
    items = [to_item(top, state.foods, state.model.threshold)]
    return {
        "image": {"width": size[0], "height": size[1]},
        "items": items,
        "total": {k: round(v, 1) for k, v in nutrition.total([i["estimate"] for i in items]).items()},
        "versions": versions(request.app),
    }


@app.get("/api/foods")
def foods(request: Request) -> dict:
    """Every dish with nutrition per 100 g and the usual portion, so the page can recalculate on its own."""
    return {
        "range": [nutrition.RANGE_LOW, nutrition.RANGE_HIGH],
        "foods": [to_food(f) for f in request.app.state.foods.values()],
        "versions": versions(request.app),
    }


@app.get("/api/health")
def health(request: Request) -> dict:
    """The server is up; versions of the model, dataset, and nutrition table."""
    return {"status": "ok", "versions": versions(request.app)}
