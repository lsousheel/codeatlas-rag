import hmac
import os
import secrets
import time
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from pydantic import BaseModel, Field
from .config import Settings
from .providers import Gemini, ProviderError
from .indexing import IndexStore
from .ingestion import repository_id
from .generation import answer_question


class ImportRequest(BaseModel):
    gemini_embeddings: bool = False
    url: str = Field(max_length=300)
    branch: str = Field(default="", max_length=200)


class LoginRequest(BaseModel):
    password: str = Field(max_length=256)


class Filters(BaseModel):
    language: str = Field(default="", max_length=30)
    path: str = Field(default="", max_length=200)
    document_type: str = Field(default="", max_length=30)
    symbol: str = Field(default="", max_length=200)


class ChatRequest(BaseModel):
    use_gemini: bool = True
    question: str = Field(min_length=1, max_length=2000)
    filters: Filters = Field(default_factory=Filters)


class BodyLimit:
    """Count actual bytes, including requests without Content-Length."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        body, size = [], 0
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            size += len(event.get("body", b""))
            if size > 16384:
                return await JSONResponse({"detail": "Request body too large."}, 413)(scope, receive, send)
            body.append(event)
            if not event.get("more_body", False):
                break
        async def replay():
            return body.pop(0) if body else await receive()
        await self.app(scope, replay, send)


def create_app(cfg=None, provider=None):
    cfg = cfg or Settings()
    if cfg.production and not cfg.public_access and (len(cfg.app_password) < 12 or len(cfg.session_secret) < 32):
        raise RuntimeError("Production requires APP_PASSWORD (12+ characters) and SESSION_SECRET (32+ characters).")
    store = IndexStore(cfg, provider or Gemini(cfg))
    signer = URLSafeTimedSerializer(cfg.session_secret or secrets.token_hex(32), salt="codeatlas-session")
    app = FastAPI(title="CodeAtlas", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = store
    failures = []
    origin = os.environ.get("RENDER_EXTERNAL_URL", "") if cfg.public_origin == "auto" else cfg.public_origin
    if cfg.production and not origin.startswith("https://"):
        raise RuntimeError("Production requires an HTTPS PUBLIC_ORIGIN or auto with RENDER_EXTERNAL_URL.")
    origins = {origin.rstrip("/")}
    if not cfg.production:
        origins.update(o.strip().rstrip("/") for o in cfg.dev_origins.split(",") if o.strip())
        app.add_middleware(CORSMiddleware, allow_origins=list(origins), allow_credentials=True,
                           allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type", "X-CodeAtlas"])

    def logged_in(request):
        if cfg.public_access or (not cfg.app_password and not cfg.production):
            return True
        try:
            return signer.loads(request.cookies.get("session", ""), max_age=cfg.session_hours*3600) == "owner"
        except (BadSignature, SignatureExpired):
            return False

    @app.middleware("http")
    async def security(request, call_next):
        path = request.url.path
        if path.startswith("/api/") and request.method != "OPTIONS":
            trigger = path == "/api/update" and request.method == "POST"
            if trigger:
                if not cfg.update_secret or not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + cfg.update_secret):
                    return JSONResponse({"detail": "Invalid update token."}, 401)
            else:
                if request.method in {"POST", "DELETE", "PUT", "PATCH"}:
                    if request.headers.get("origin", "").rstrip("/") not in origins or request.headers.get("x-codeatlas") != "1":
                        return JSONResponse({"detail": "Cross-site request rejected."}, 403)
                if path not in {"/api/session", "/api/login"} and not logged_in(request):
                    return JSONResponse({"detail": "Please sign in."}, 401)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.add_middleware(BodyLimit)

    @app.exception_handler(ProviderError)
    async def provider_error(request, exc):
        return JSONResponse({"detail": str(exc)}, exc.status)

    @app.exception_handler(ValueError)
    async def value_error(request, exc):
        return JSONResponse({"detail": str(exc)}, 400)

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    @app.get("/api/session")
    def session(request: Request):
        return {"authenticated": logged_in(request), "password_required": bool(cfg.app_password) and not cfg.public_access}

    @app.post("/api/login")
    def login(body: LoginRequest, response: Response):
        now = time.monotonic()
        with store.lock:
            failures[:] = [t for t in failures if now - t < 300]
            if len(failures) >= 10:
                raise HTTPException(429, "Too many login attempts. Wait five minutes.")
            if not hmac.compare_digest(body.password.encode(), cfg.app_password.encode()):
                failures.append(now)
                raise HTTPException(401, "Incorrect password.")
        response.set_cookie("session", signer.dumps("owner"), httponly=True, secure=cfg.production,
                            samesite="strict", max_age=cfg.session_hours*3600)
        return {"authenticated": True}

    @app.post("/api/logout")
    def logout(response: Response):
        response.delete_cookie("session")
        return {"ok": True}

    @app.get("/api/status")
    def status():
        result = store.snapshot()
        if result["repository"]:
            result["repository"] = {k: v for k, v in result["repository"].items() if k != "file_hashes"}
        return result

    @app.post("/api/import", status_code=202)
    def start(body: ImportRequest):
        store.start(repository_id(body.url), body.branch, body.gemini_embeddings)
        return {"accepted": True}

    @app.post("/api/reindex", status_code=202)
    @app.post("/api/update", status_code=202)
    def reindex():
        with store.lock:
            if not store.active:
                raise HTTPException(409, "No active repository. Import one first.")
            repo, branch = store.active[0]["repo"], store.active[0]["branch"]
        store.start(repo, branch, store.active[0].get("gemini_embeddings", False))
        return {"accepted": True}

    @app.delete("/api/index")
    def clear():
        store.clear()
        return {"ok": True}

    @app.get("/api/history")
    def history():
        with store.lock:
            return store.history(store.active[0]["repo"], store.active[0]["revision"]) if store.active else []

    @app.post("/api/chat")
    def chat(body: ChatRequest):
        if not store.chat_lock.acquire(blocking=False):
            raise HTTPException(409, "Another answer is being generated. Please wait.")
        try:
            return answer_question(store, body.question, body.filters.model_dump(), body.use_gemini)
        finally:
            store.chat_lock.release()

    frontend = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if frontend.exists():
        app.mount("/assets", StaticFiles(directory=frontend / "assets"), name="assets")

        @app.get("/")
        def index():
            return FileResponse(frontend / "index.html")

        @app.get("/favicon.svg")
        def favicon():
            return FileResponse(frontend / "favicon.svg")
    return app


app = create_app()
