"""FastAPI server for the Flet mobile client.

All provider credentials and the FAISS index remain on the server. The API
delegates persistence, search, quota, and administration behavior to the
existing services rather than defining a second data model.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
import base64
import hashlib
import json
import logging
import os
import re
import secrets as random_secrets
import threading
import time
import uuid
from typing import Any, Literal
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from google.api_core.exceptions import GoogleAPIError
from langchain_google_genai._common import GoogleGenerativeAIError
from pydantic import BaseModel, Field
from fastapi.responses import PlainTextResponse

from services.admin_logic import (
    hash_settings_password,
    process_admin_login,
    process_guest_login,
    question_is_allowed,
    verify_admin_code,
)
from services.admin_session import (
    create_admin_session_token,
    get_admin_session_epoch,
    revoke_all_admin_sessions,
    verify_admin_session_token,
)
from services.ai_service import (
    ChatKeyQuotaExceeded,
    answer_question,
    evaluate_answer_samples,
    find_source_link_matches,
    get_available_chat_models,
    is_source_link_request,
    load_search_index,
    summarize_faq_questions,
    transcribe_audio,
)
from services.firestore_store import (
    SAVED_CHAT_LIMIT,
    ChatStoreError,
    SavedChatLimitError,
    credentials_json_from_secrets,
    delete_all_user_chats,
    delete_user_chat,
    delete_users_without_name_and_recount,
    enqueue_guest_question,
    enqueue_question_answer,
    export_admin_users_csv,
    firestore_status,
    firestore_write_health,
    flush_recent_errors,
    get_active_chat_id,
    get_admin_chat_history,
    get_admin_faq,
    get_admin_recent_errors,
    get_admin_statistics,
    get_admin_user_chats,
    get_admin_user_page,
    get_answer_quality_page,
    get_answer_quality_summary,
    get_answer_reviews,
    get_device_firestore_client,
    get_firestore_client,
    get_runtime_config,
    get_saved_chats,
    get_users_without_name,
    load_chat_history,
    save_answer_reviews,
    save_named_chat,
    save_settings_password_hash,
    save_user_name,
    submit_answer_feedback,
    update_admin_user_policy,
    update_runtime_config,
)
from services.key_pool import (
    KEY_GROUPS,
    KeyPoolError,
    add_key,
    get_available_keys,
    get_key_status,
    get_keys,
    get_model_order,
    invalidate_cache,
    mask_key,
    ordered_models,
    record_quota,
    redact_secrets,
    remove_key,
    save_model_order,
    set_key_enabled,
)
from services.model_router import router
from services.perf_monitor import recent_admin_menu_runs, recent_runs
from services.gdrive_service import (
    create_oauth_authorization,
    load_cached_credentials,
    save_oauth_callback,
)
from services.sync_manager import DriveSyncManager
from services.user_profile import validate_user_name

logger = logging.getLogger(__name__)
_UID_RE = re.compile(r"^[a-f0-9]{16,32}$")
_WIB = ZoneInfo("Asia/Jakarta")
_GUEST_SESSION_TTL = 8 * 60 * 60
_guest_lock = threading.Lock()
_guest_sessions: dict[str, dict[str, Any]] = {}
_oauth_lock = threading.Lock()
_oauth_flows: dict[str, tuple[Any, str, float]] = {}


def _read_runtime_secrets() -> dict[str, Any]:
    import tomllib
    for sp in ("/etc/secrets/secrets.toml", ".streamlit/secrets.toml"):
        if os.path.isfile(sp):
            with open(sp, "rb") as f:
                for k, v in tomllib.load(f).items():
                    os.environ.setdefault(k, json.dumps(v) if isinstance(v, (dict, list)) else str(v))
    os.environ.setdefault("GOOGLE_API_KEY_INDEX", os.environ.get("GOOGLE_API_KEY", ""))
    """Read server configuration from environment variables only."""
    values: dict[str, Any] = dict(os.environ)
    firebase_json = values.get("FIREBASE_SERVICE_ACCOUNT", "").strip()
    if firebase_json:
        import json

        try:
            parsed = json.loads(firebase_json)
        except json.JSONDecodeError as error:
            raise RuntimeError("FIREBASE_SERVICE_ACCOUNT bukan JSON yang valid.") from error
        if not isinstance(parsed, dict):
            raise RuntimeError("FIREBASE_SERVICE_ACCOUNT kedah mangrupa JSON object.")
        values["FIREBASE_SERVICE_ACCOUNT"] = parsed
    credentials_path = values.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if not values.get("FIREBASE_SERVICE_ACCOUNT") and credentials_path:
        import json
        from pathlib import Path

        path = Path(credentials_path)
        if path.is_file():
            try:
                values["FIREBASE_SERVICE_ACCOUNT"] = json.loads(
                    path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    "Kredensial Firebase dari GOOGLE_APPLICATION_CREDENTIALS "
                    "tidak dapat dibaca."
                ) from error
    return values


def _device_uid(value: str) -> str:
    if not _UID_RE.fullmatch(value):
        raise HTTPException(status_code=422, detail="ID alat henteu valid.")
    return value


def _state(request: Request) -> Any:
    return request.app.state


def _firestore_for_uid(request: Request, uid: str) -> Any | None:
    return get_device_firestore_client(
        request.app.state.firestore,
        device_resolved=bool(_UID_RE.fullmatch(uid)),
    )


def _refresh_index_after_sync(request: Request) -> None:
    snapshot = request.app.state.manager.snapshot()
    result = snapshot.get("result")
    generation = int(snapshot.get("generation", 0))
    if (
        generation <= request.app.state.index_generation
        or not isinstance(result, dict)
        or not result.get("index_updated")
    ):
        return
    records = _key_records(request, "indexing")
    if not records:
        return
    try:
        index = request.app.state.manager.load_local_index(
            request.app.state.folder_id,
            records[0].key,
        )
    except Exception as error:
        logger.exception("Updated FAISS index could not be loaded after Drive sync.")
        raise HTTPException(
            status_code=503,
            detail=f"Index hasil sinkron teu tiasa dimuat ({type(error).__name__}).",
        ) from error
    request.app.state.index = index
    request.app.state.index_generation = generation


def _key_records(request: Request, group: str, *, admin: bool = False) -> list[Any]:
    try:
        return list(
            get_available_keys(
                group,
                request.app.state.firestore,
                request.app.state.secrets,
            )
            if not admin
            else get_keys(
                group,
                request.app.state.firestore,
                request.app.state.secrets,
                refresh=True,
                admin=True,
            )
        )
    except KeyPoolError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def _admin_user(request: Request, uid: str) -> dict[str, Any]:
    if not verify_admin_session_token(
        request.state.admin_token,
        uid,
        int(request.app.state.admin_epoch),
        request.app.state.secrets,
    ):
        raise HTTPException(status_code=401, detail="Sesi admin teu valid.")
    return {"uid": uid}


def require_admin(
    request: Request,
    x_device_uid: str = Header(alias="X-Device-Uid"),
    authorization: str = Header(alias="Authorization"),
) -> dict[str, Any]:
    uid = _device_uid(x_device_uid)
    scheme, _, token = authorization.partition(" ")
    if scheme.casefold() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Sesi admin diperyogikeun.")
    request.state.admin_token = token
    epoch = get_admin_session_epoch(request.app.state.firestore)
    if epoch is not None:
        request.app.state.admin_epoch = epoch
    return _admin_user(request, uid)


class CodeRequest(BaseModel):
    code: str = Field(min_length=1, max_length=256)


class GuestLoginRequest(BaseModel):
    code: str = Field(default="", max_length=256)


class ProfileRequest(BaseModel):
    name: str = Field(max_length=100)


class ChatRequest(BaseModel):
    question: str = Field(default="", max_length=20_000)
    media: list[dict[str, str]] = Field(default_factory=list, max_length=5)
    api_key_override: str = Field(default="", max_length=512)
    chat_id: str | None = Field(default=None, max_length=32)
    previous_question: str = Field(default="", max_length=300)


class FeedbackRequest(BaseModel):
    chat_id: str = Field(min_length=1, max_length=32)
    answer_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    question: str
    answer: str
    rating: Literal["cocok", "Teu cocok"]
    reason: str | None = None
    quality_metrics: dict[str, Any] = Field(default_factory=dict)
    sources: list[dict[str, str]] = Field(default_factory=list, max_length=3)


class SaveChatRequest(BaseModel):
    chat_id: str = Field(min_length=1, max_length=32)
    name: str = Field(min_length=1, max_length=60)


class AdminPolicyRequest(BaseModel):
    blocked: bool
    daily_question_limit: int = Field(ge=0, le=10_000)


class RuntimeRequest(BaseModel):
    maintenance: bool | None = None
    announcement: str | None = Field(default=None, max_length=1000)
    daily_question_limit: int | None = Field(default=None, ge=0, le=10_000)
    guest_daily_question_limit: int | None = Field(default=None, ge=1, le=10_000)
    guest_emergency_enabled: bool | None = None
    guest_emergency_expires_at: str | None = Field(default=None, max_length=64)


class AdminKeyRequest(BaseModel):
    group: Literal["chat", "indexing", "admin"]
    sid: str | None = None
    key: str | None = Field(default=None, max_length=512)
    label: str | None = Field(default=None, max_length=60)
    enabled: bool | None = None


class ModelOrderRequest(BaseModel):
    mode: Literal["automatic", "manual"]
    models: list[str] = Field(default_factory=list, max_length=40)


class FeedbackReviewsRequest(BaseModel):
    reviews: list[dict[str, str]] = Field(max_length=20)


class DeleteUsersRequest(BaseModel):
    confirmed_uids: list[str] = Field(max_length=500)


class OAuthCallbackRequest(BaseModel):
    callback_url: str = Field(min_length=1, max_length=4096)


class SettingsPasswordRequest(BaseModel):
    password: str = Field(min_length=1, max_length=256)
    confirmation: str | None = Field(default=None, max_length=256)


def _new_guest_ticket(uid: str) -> str:
    ticket = random_secrets.token_urlsafe(32)
    with _guest_lock:
        now = time.monotonic()
        expired = [
            key
            for key, session in _guest_sessions.items()
            if session["expires_at"] <= now
        ]
        for key in expired:
            _guest_sessions.pop(key, None)
        _guest_sessions[ticket] = {
            "uid": uid,
            "expires_at": now + _GUEST_SESSION_TTL,
            "day": "",
            "questions": 0,
        }
    return ticket


def require_guest(
    request: Request,
    x_device_uid: str = Header(alias="X-Device-Uid"),
    x_guest_token: str = Header(alias="X-Guest-Token"),
) -> str:
    uid = _device_uid(x_device_uid)
    with _guest_lock:
        session = _guest_sessions.get(x_guest_token)
        if (
            session is None
            or session["uid"] != uid
            or session["expires_at"] <= time.monotonic()
        ):
            _guest_sessions.pop(x_guest_token, None)
            raise HTTPException(status_code=401, detail="Sesi tamu kedah diulang.")
    return uid


@asynccontextmanager
async def lifespan(api: FastAPI):
    secrets_map = _read_runtime_secrets()
    firebase_json = credentials_json_from_secrets(secrets_map)
    firestore = get_firestore_client(firebase_json)
    manager = DriveSyncManager()
    api.state.secrets = secrets_map
    api.state.firestore = firestore
    api.state.manager = manager
    api.state.folder_id = str(secrets_map.get("GOOGLE_DRIVE_FOLDER_ID", "")).strip()
    api.state.index = None
    api.state.index_generation = int(manager.snapshot()["generation"])

    index_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "faiss_index", "index.faiss"
    )
    if os.path.isfile(index_path):
        indexing_keys = _key_records_for_startup(firestore, secrets_map)
        if not indexing_keys:
            raise RuntimeError(
                "Index FAISS aya, nanging teu aya GOOGLE_API_KEY_INDEX "
                "atanapi key indexing anu aktip pikeun ngamuat index."
            )
        api.state.index = load_search_index(indexing_keys[0].key)
    epoch = get_admin_session_epoch(firestore)
    api.state.admin_epoch = epoch if epoch is not None else 0
    yield


def _key_records_for_startup(client: Any, secrets_map: dict[str, Any]) -> list[Any]:
    try:
        return list(get_available_keys("indexing", client, secrets_map))
    except KeyPoolError as error:
        raise RuntimeError(f"Key indexing teu tiasa dimuat: {error}") from error


app = FastAPI(
    title="JH Asisten AI API",
    description="Backend server-side untuk aplikasi Android Flet.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    index = request.app.state.index
    return {
        "status": "ok",
        "index_loaded": index is not None,
        "firestore": firestore_status(),
    }


@app.post("/api/session/{uid}/guest")
def guest_login(
    uid: str,
    body: GuestLoginRequest,
    request: Request,
) -> dict[str, str]:
    uid = _device_uid(uid)
    guest_hash = str(request.app.state.secrets.get("GUEST_CODE_HASH", "") or "")
    runtime = get_runtime_config(request.app.state.firestore)
    emergency = bool(runtime.get("guest_emergency_enabled"))
    if not emergency:
        login_state: dict[str, object] = {}
        if not process_guest_login(
            body.code,
            guest_hash,
            login_state,
            time.monotonic(),
            uid,
        ):
            raise HTTPException(
                status_code=401,
                detail=str(
                    login_state.get("_guest_login_notice", "Sandi mode tamu salah.")
                ),
            )
    return {"guest_token": _new_guest_ticket(uid)}


@app.post("/api/session/{uid}/admin")
def admin_login(uid: str, body: CodeRequest, request: Request) -> dict[str, Any]:
    uid = _device_uid(uid)
    admin_hash = str(request.app.state.secrets.get("ADMIN_CODE_HASH", "") or "")
    login_state: dict[str, object] = {}
    if not process_admin_login(
        body.code,
        admin_hash,
        login_state,
        time.monotonic(),
        uid,
    ):
        raise HTTPException(
            status_code=401,
            detail=str(login_state.get("_admin_login_notice", "Kode admin salah.")),
        )
    client = request.app.state.firestore
    epoch = get_admin_session_epoch(client, force_refresh=True)
    if epoch is None:
        raise HTTPException(status_code=503, detail="Firestore teu sayogi.")
    try:
        token = create_admin_session_token(uid, epoch, request.app.state.secrets)
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    request.app.state.admin_epoch = epoch
    return {"token": token, "expires_in": 30 * 24 * 60 * 60}


@app.get("/api/session/{uid}/admin")
def validate_admin_session(
    uid: str,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, bool]:
    return {"valid": True}


@app.get("/api/user/{uid}/bootstrap")
def bootstrap(
    uid: str,
    request: Request,
    guest: bool = False,
    guest_uid: str | None = None,
) -> dict[str, Any]:
    uid = _device_uid(uid)
    runtime = get_runtime_config(request.app.state.firestore)
    public_runtime = {
        key: runtime.get(key)
        for key in (
            "maintenance",
            "announcement",
            "daily_question_limit",
            "guest_daily_question_limit",
            "guest_emergency_enabled",
            "guest_emergency_expires_at",
        )
    }
    if guest:
        return {
            "guest": True,
            "chat_id": uuid.uuid4().hex[:12],
            "messages": [],
            "history_stats": {},
            "saved_chats": [],
            "runtime": public_runtime,
            "index_ready": request.app.state.index is not None,
            "document_count": len(
                getattr(request.app.state.index, "index_to_docstore_id", {})
            ),
        }
    _refresh_index_after_sync(request)
    client = _firestore_for_uid(request, uid)
    chat_id = get_active_chat_id(client, uid) or uuid.uuid4().hex[:12]
    messages, history_stats = load_chat_history(client, uid, chat_id)
    try:
        saved = get_saved_chats(client, uid)
    except ChatStoreError:
        saved = []
    return {
        "guest": False,
        "chat_id": chat_id,
        "messages": messages,
        "history_stats": history_stats,
        "saved_chats": saved,
        "runtime": public_runtime,
        "index_ready": request.app.state.index is not None,
        "document_count": len(
            getattr(request.app.state.index, "index_to_docstore_id", {})
        ),
    }


@app.post("/api/user/{uid}/profile")
def profile(uid: str, body: ProfileRequest, request: Request) -> dict[str, str]:
    uid = _device_uid(uid)
    try:
        name = validate_user_name(body.name)
        save_user_name(_firestore_for_uid(request, uid), uid, name)
    except (ValueError, ChatStoreError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"name": name}


@app.get("/api/user/{uid}/history/{chat_id}")
def history(uid: str, chat_id: str, request: Request) -> dict[str, Any]:
    uid = _device_uid(uid)
    messages, stats = load_chat_history(_firestore_for_uid(request, uid), uid, chat_id)
    return {"messages": messages, "history_stats": stats}


@app.get("/api/user/{uid}/saved-chats")
def saved_chats(uid: str, request: Request) -> dict[str, Any]:
    uid = _device_uid(uid)
    try:
        chats = get_saved_chats(_firestore_for_uid(request, uid), uid)
    except ChatStoreError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"items": chats, "limit": SAVED_CHAT_LIMIT}


@app.post("/api/user/{uid}/saved-chats")
def create_saved_chat(
    uid: str, body: SaveChatRequest, request: Request
) -> dict[str, Any]:
    uid = _device_uid(uid)
    try:
        items = save_named_chat(
            _firestore_for_uid(request, uid), uid, body.chat_id, body.name
        )
    except SavedChatLimitError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except (ChatStoreError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"items": items}


@app.delete("/api/user/{uid}/history/{chat_id}")
def delete_chat(uid: str, chat_id: str, request: Request) -> dict[str, Any]:
    uid = _device_uid(uid)
    try:
        result = delete_user_chat(_firestore_for_uid(request, uid), uid, chat_id)
    except (ChatStoreError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return result


@app.delete("/api/user/{uid}/history")
def delete_all_chats(uid: str, request: Request) -> dict[str, bool]:
    uid = _device_uid(uid)
    try:
        delete_all_user_chats(_firestore_for_uid(request, uid), uid)
    except ChatStoreError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"deleted": True}


def _decode_media_parts(parts: list[dict[str, str]]) -> list[dict[str, str]]:
    if len(parts) > 5:
        raise HTTPException(status_code=413, detail="Maksimal opat gambar sareng hiji audio.")
    total = 0
    result: list[dict[str, str]] = []
    image_count = 0
    for part in parts:
        kind = part.get("type")
        mime_type = part.get("mime_type", "")
        data = part.get("data", "")
        if part.get("source_type") != "base64" or not data:
            raise HTTPException(status_code=422, detail="Lampiran henteu valid.")
        try:
            raw = base64.b64decode(data, validate=True)
        except (ValueError, TypeError) as error:
            raise HTTPException(status_code=422, detail="Base64 lampiran henteu valid.") from error
        total += len(raw)
        if total > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Total ukuran lampiran maksimal 10 MB.")
        if kind == "file":
            image_count += 1
            if image_count > 4 or mime_type not in {"image/jpeg", "image/png", "image/webp"}:
                raise HTTPException(status_code=422, detail="Gambar lampiran henteu didukung.")
        elif kind != "audio" or not mime_type.startswith("audio/"):
            raise HTTPException(status_code=422, detail="Jenis lampiran henteu didukung.")
        result.append({**part, "mime_type": mime_type})
    return result


def _build_chat_keys(request: Request, override: str) -> list[str]:
    if override.strip():
        return [override.strip()]
    records = _key_records(request, "chat")
    return [item.key for item in records]


def _answer_chat(
    request: Request,
    uid: str,
    body: ChatRequest,
    *,
    guest: bool,
    guest_token: str | None = None,
) -> dict[str, Any]:
    _refresh_index_after_sync(request)
    media = _decode_media_parts(body.media)
    chat_keys = _build_chat_keys(request, body.api_key_override)
    if not chat_keys:
        raise HTTPException(status_code=503, detail="API key chat teu sayogi.")

    parts_for_model: list[dict[str, str]] = []
    image_previews: list[str] = []
    audio_preview: dict[str, str] | None = None
    processing_error: Exception | None = None
    question_parts = [body.question.strip()]
    try:
        for part in media:
            raw = base64.b64decode(part["data"], validate=True)
            if part["type"] == "file":
                image_previews.append(part["data"])
                parts_for_model.append(part)
            else:
                transcript = transcribe_audio(
                    raw,
                    part["mime_type"],
                    api_key=chat_keys[0],
                    session_key_override=bool(body.api_key_override),
                )
                question_parts.append(transcript)
                audio_preview = {"data": part["data"], "mime_type": part["mime_type"]}
    except (GoogleAPIError, GoogleGenerativeAIError, ValueError, RuntimeError) as error:
        processing_error = error

    question = "\n\n".join(value for value in question_parts if value)
    if processing_error:
        question = body.question.strip() or "Pesan suanten tanapi gambar terlampir."
    elif not question and image_previews:
        question = "Jelaskan gambar yang saya lampirkan."
    if not question:
        raise HTTPException(status_code=422, detail="Pertanyaan atanapi lampiran kedah dieusi.")
    if body.api_key_override and not body.api_key_override.strip():
        raise HTTPException(status_code=422, detail="API key sesi henteu valid.")
    displayed_question = body.question.strip()
    if not displayed_question and image_previews:
        displayed_question = "Jelaskan gambar yang saya lampirkan."
    if processing_error and not displayed_question:
        displayed_question = "Pesan suanten tanapi gambar terlampir."
    if len(question_parts) > 1 and question_parts[1]:
        displayed_question = (
            f"{displayed_question}\n\n🎙️ {question_parts[1]}"
            if displayed_question
            else f"🎙️ {question_parts[1]}"
        )

    runtime = get_runtime_config(request.app.state.firestore)
    if bool(runtime.get("maintenance")):
        raise HTTPException(status_code=503, detail="Aplikasi nuju dina mode perawatan.")
    client = _firestore_for_uid(request, uid)
    chat_id = body.chat_id or (
        uuid.uuid4().hex[:12] if guest else get_active_chat_id(client, uid)
    )
    chat_id = chat_id or uuid.uuid4().hex[:12]
    messages: list[dict[str, Any]] = []
    history_stats: dict[str, Any] = {}
    if not guest:
        messages, history_stats = load_chat_history(client, uid, chat_id)
        allowed, notice = question_is_allowed(
            history_stats, int(runtime.get("daily_question_limit", 0))
        )
        if not allowed and not body.api_key_override:
            raise HTTPException(status_code=429, detail=notice)
    else:
        guest_day = datetime.now(_WIB).strftime("%Y%m%d")
        guest_limit = int(runtime.get("guest_daily_question_limit", 10))
        with _guest_lock:
            matching_session = _guest_sessions.get(guest_token or "")
            if (
                matching_session is None
                or matching_session["uid"] != uid
                or matching_session["expires_at"] <= time.monotonic()
            ):
                raise HTTPException(status_code=401, detail="Sesi tamu kedah diulang.")
            if matching_session["day"] != guest_day:
                matching_session["day"] = guest_day
                matching_session["questions"] = 0
            if guest_limit > 0 and matching_session["questions"] >= guest_limit:
                raise HTTPException(
                    status_code=429,
                    detail=f"Batas patarosan tamu dinten ieu ({guest_limit}) parantos kahontal.",
                )
            matching_session["questions"] += 1

    if messages and len(question.split()) <= 12:
        previous_question = next(
            (
                str(message.get("content", ""))
                for message in reversed(messages)
                if message.get("role") == "user"
            ),
            "",
        )
    elif guest and body.previous_question.strip() and len(question.split()) <= 12:
        previous_question = body.previous_question.strip()
        question = f"{previous_question[:300]} {question}"
        if previous_question:
            question = f"{previous_question[:300]} {question}"

    index = request.app.state.index
    answer_error: Exception | None = processing_error
    if processing_error:
        answer = (
            "Pesan tidak dapat diproses: "
            f"{redact_secrets(processing_error, chat_keys)}"
        )
        sources = []
        metrics = {"latency_ms": 0, "source_count": 0, "fallback": False}
    elif is_source_link_request(question) and not parts_for_model:
        sources = find_source_link_matches(question, index)
        answer = (
            "ieu tautan sumber anu paling cocok:"
            if sources
            else "hapunten teu kapendak kitabna."
        )
        metrics: dict[str, Any] = {
            "latency_ms": 0,
            "source_count": len(sources),
            "fallback": False,
            "model_used": None,
            "source_context": [],
        }
    elif index is None and not parts_for_model:
        answer = "kitab nuju di bereskeun. taroskeun deui kin pami kitab tos beres."
        sources = []
        metrics = {"latency_ms": 0, "source_count": 0, "fallback": False}
    else:
        quality: dict[str, Any] = {}
        api_key_override = bool(body.api_key_override)
        models: list[str] = []
        try:
            models = get_available_chat_models(chat_keys[0], background=True)
            model_order = get_model_order(
                request.app.state.firestore, request.app.state.secrets
            )
            models = ordered_models(models, model_order)
        except Exception as error:
            logger.warning("Model-list lookup failed: %s", type(error).__name__)

        def capture(metadata: dict[str, Any]) -> None:
            quality.update(metadata)

        try:
            def on_model_quota(
                key: str,
                model: str,
                error: BaseException,
            ) -> None:
                record_quota(
                    "chat",
                    request.app.state.firestore,
                    request.app.state.secrets,
                    key,
                    error,
                    model=model,
                )

            answer, sources = answer_question(
                index,
                question,
                api_key=chat_keys[0],
                media_parts=parts_for_model,
                force_local_search=bool(request.app.state.manager.is_index_busy()),
                api_key_candidates=chat_keys[1:],
                model_names=models,
                on_model_quota=on_model_quota,
                on_metadata=capture,
                session_key_override=api_key_override,
            )
        except ChatKeyQuotaExceeded as error:
            answer_error = error
            answer = redact_secrets(error, chat_keys)
            sources = []
        except (GoogleAPIError, GoogleGenerativeAIError, ValueError, RuntimeError) as error:
            answer_error = error
            answer = f"Pencarian gagal: {redact_secrets(error, chat_keys)}"
            sources = []
        if answer_error:
            metrics = {
                "latency_ms": 0,
                "source_count": 0,
                "fallback": False,
                "source_context": [],
            }
        else:
            metrics = quality or {
                "latency_ms": 0,
                "source_count": len(sources),
                "fallback": False,
                "source_context": [],
            }
    answer_id = uuid.uuid4().hex
    user_message: dict[str, Any] = {
        "role": "user",
        "content": displayed_question,
        "images": image_previews,
    }
    if audio_preview is not None:
        user_message["audio"] = audio_preview
    assistant_message = {
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "answer_id": answer_id,
        "quality_metrics": metrics,
        "source_context": metrics.get("source_context", []),
    }
    if guest:
        enqueue_guest_question(request.app.state.firestore)
    else:
        enqueue_question_answer(
            client,
            uid,
            chat_id,
            displayed_question,
            answer,
            sources,
            count_for_daily_limit=not bool(body.api_key_override),
            answer_id=answer_id,
            quality_metrics=metrics,
            model_used=str(metrics.get("model_used") or "") or None,
        )
    return {
        "chat_id": chat_id,
        "messages": [user_message, assistant_message],
        "answer": answer,
        "sources": sources,
        "answer_id": answer_id,
        "quality_metrics": metrics,
        "error": answer if answer_error else None,
    }


@app.post("/api/user/{uid}/chat")
def user_chat(
    uid: str,
    body: ChatRequest,
    request: Request,
    guest_token: str | None = Header(default=None, alias="X-Guest-Token"),
) -> dict[str, Any]:
    uid = _device_uid(uid)
    guest = False
    if guest_token:
        with _guest_lock:
            session = _guest_sessions.get(guest_token)
            guest = bool(
                session
                and session["uid"] == uid
                and session["expires_at"] > time.monotonic()
            )
        if not guest:
            raise HTTPException(status_code=401, detail="Sesi tamu kedah diulang.")
    elif not _UID_RE.fullmatch(uid):
        raise HTTPException(status_code=422, detail="ID alat henteu valid.")
    return _answer_chat(
        request,
        uid,
        body,
        guest=guest,
        guest_token=guest_token if guest else None,
    )


@app.post("/api/user/{uid}/feedback")
def submit_feedback(
    uid: str, body: FeedbackRequest, request: Request
) -> dict[str, bool]:
    uid = _device_uid(uid)
    _, stats = load_chat_history(
        _firestore_for_uid(request, uid), uid, body.chat_id
    )
    try:
        saved = submit_answer_feedback(
            _firestore_for_uid(request, uid),
            uid=uid,
            name=str(stats.get("name", "")),
            chat_id=body.chat_id,
            answer_id=body.answer_id,
            question=body.question,
            answer=body.answer,
            rating=body.rating,
            reason=body.reason,
            quality_metrics=body.quality_metrics,
            sources=body.sources,
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"saved": saved}


@app.post("/api/user/{uid}/guest-chat")
def guest_chat(
    uid: str,
    body: ChatRequest,
    request: Request,
    guest_uid: str = Header(alias="X-Device-Uid"),
    guest_token: str = Header(alias="X-Guest-Token"),
) -> dict[str, Any]:
    validated_uid = _device_uid(uid)
    if validated_uid != guest_uid:
        raise HTTPException(status_code=401, detail="ID sesi tamu henteu cocog.")
    with _guest_lock:
        session = _guest_sessions.get(guest_token)
        if (
            session is None
            or session["uid"] != validated_uid
            or session["expires_at"] <= time.monotonic()
        ):
            _guest_sessions.pop(guest_token, None)
            raise HTTPException(status_code=401, detail="Sesi tamu kedah diulang.")
    return _answer_chat(
        request,
        validated_uid,
        body,
        guest=True,
        guest_token=guest_token,
    )


@app.post("/api/settings/verify")
def verify_settings_password(
    request: Request,
    body: CodeRequest,
) -> dict[str, bool]:
    runtime = get_runtime_config(request.app.state.firestore)
    saved_hash = str(runtime.get("settings_password_hash", "") or "")
    configured = str(request.app.state.secrets.get("SETTINGS_PASSWORD", "") or "")
    valid = (
        verify_admin_code(body.code, saved_hash)
        if saved_hash
        else bool(configured and body.code == configured)
    )
    return {"valid": valid}


@app.get("/api/admin/{uid}/overview")
def admin_overview(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, Any]:
    client = request.app.state.firestore
    try:
        statistics = get_admin_statistics(client)
        quality = get_answer_quality_summary(client)
    except Exception as error:
        raise HTTPException(status_code=503, detail="Data admin teu sayogi.") from error
    runtime = get_runtime_config(client)
    runtime.pop("settings_password_hash", None)
    return {
        "statistics": statistics,
        "quality": quality,
        "runtime": runtime,
        "firestore": firestore_status(),
        "write_health": firestore_write_health(),
    }


@app.get("/api/admin/{uid}/users")
def admin_users(
    uid: str,
    request: Request,
    name_query: str = "",
    cursor_name: str | None = None,
    cursor_uid: str | None = None,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    cursor = (
        (cursor_name, cursor_uid)
        if cursor_name is not None and cursor_uid is not None
        else None
    )
    return get_admin_user_page(
        request.app.state.firestore,
        name_query=name_query,
        start_after=cursor,
        page_size=25,
    )


@app.get("/api/admin/{uid}/users/{user_uid}/chats")
def admin_user_chats(
    uid: str,
    user_uid: str,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    return {"items": get_admin_user_chats(request.app.state.firestore, _device_uid(user_uid))}


@app.get("/api/admin/{uid}/users/{user_uid}/history/{chat_id}")
def admin_chat_history(
    uid: str,
    user_uid: str,
    chat_id: str,
    request: Request,
    keyword: str = "",
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    return {
        "items": get_admin_chat_history(
            request.app.state.firestore,
            _device_uid(user_uid),
            chat_id,
            keyword,
        )
    }


@app.patch("/api/admin/{uid}/users/{user_uid}")
def set_admin_user_policy(
    uid: str,
    user_uid: str,
    body: AdminPolicyRequest,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, bool]:
    try:
        update_admin_user_policy(
            request.app.state.firestore,
            _device_uid(user_uid),
            blocked=body.blocked,
            daily_question_limit=body.daily_question_limit,
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"saved": True}


@app.get("/api/admin/{uid}/quality")
def admin_quality(
    uid: str,
    request: Request,
    filter_type: str = "Sadayana",
    filter_value: str = "",
    cursor: str | None = None,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    start_after: Any = cursor
    if cursor:
        try:
            decoded_cursor = json.loads(cursor)
        except json.JSONDecodeError:
            decoded_cursor = None
        if isinstance(decoded_cursor, list) and len(decoded_cursor) == 2:
            start_after = (str(decoded_cursor[0]), str(decoded_cursor[1]))
    page = get_answer_quality_page(
        request.app.state.firestore,
        filter_type=filter_type,
        filter_value=filter_value,
        start_after=start_after,
        page_size=25,
    )
    page["summary"] = get_answer_quality_summary(request.app.state.firestore)
    page["reviews"] = get_answer_reviews(
        request.app.state.firestore,
        [str(item.get("answer_id", "")) for item in page.get("items", [])],
    )
    return page


@app.post("/api/admin/{uid}/quality/evaluate")
def evaluate_quality(
    uid: str,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    keys = _key_records(request, "admin")
    if not keys:
        raise HTTPException(status_code=503, detail="API key admin teu sayogi.")
    samples = get_answer_quality_page(request.app.state.firestore, page_size=25)
    try:
        result = evaluate_answer_samples(
            samples.get("items", []),
            [key.key for key in keys],
            on_key_quota=lambda key, error: record_quota(
                "admin",
                request.app.state.firestore,
                request.app.state.secrets,
                key,
                error,
            ),
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    return {"items": result}


@app.put("/api/admin/{uid}/quality/reviews")
def store_quality_reviews(
    uid: str,
    body: FeedbackReviewsRequest,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, bool]:
    try:
        save_answer_reviews(request.app.state.firestore, body.reviews)
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"saved": True}


@app.get("/api/admin/{uid}/faq")
def admin_faq(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, Any]:
    items = get_admin_faq(request.app.state.firestore)
    fingerprint = hashlib.sha256(
        json.dumps(items, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    snapshot = (
        request.app.state.firestore.collection("admin_cache")
        .document("faq_summary")
        .get(timeout=5.0, retry=None)
        if request.app.state.firestore is not None
        else None
    )
    saved = snapshot.to_dict() if snapshot is not None else {}
    summary = (
        str(saved.get("summary", ""))
        if saved and saved.get("fingerprint") == fingerprint
        else ""
    )
    return {"items": items, "fingerprint": fingerprint, "summary": summary}


@app.post("/api/admin/{uid}/faq/summary")
def summarize_faq(
    uid: str,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, str]:
    keys = _key_records(request, "admin")
    if not keys:
        raise HTTPException(status_code=503, detail="API key admin teu sayogi.")
    items = get_admin_faq(request.app.state.firestore)
    try:
        summary = summarize_faq_questions(
            items,
            [key.key for key in keys],
            on_key_quota=lambda key, error: record_quota(
                "admin",
                request.app.state.firestore,
                request.app.state.secrets,
                key,
                error,
            ),
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    fingerprint = hashlib.sha256(
        json.dumps(items, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    saved = False
    client = request.app.state.firestore
    if client is not None:
        client.collection("admin_cache").document("faq_summary").set(
            {
                "fingerprint": fingerprint,
                "summary": summary,
                "updated_at": datetime.now(_WIB),
            },
            timeout=10.0,
        )
        saved = True
    return {"summary": summary, "saved": saved, "fingerprint": fingerprint}


@app.get("/api/admin/{uid}/keys")
def admin_keys(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for group in KEY_GROUPS:
        records = _key_records(request, group, admin=True)
        result[group] = [
            {
                "sid": record.sid,
                "label": record.label,
                "enabled": record.enabled,
                "status": get_key_status(record),
                "masked": mask_key(record.key),
            }
            for record in records
        ]
    return result


@app.post("/api/admin/{uid}/keys")
def create_admin_key(
    uid: str,
    body: AdminKeyRequest,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    if not body.key:
        raise HTTPException(status_code=422, detail="API key kedah dieusi.")
    try:
        item = add_key(
            body.group,
            request.app.state.firestore,
            request.app.state.secrets,
            body.key,
            body.label or "",
        )
    except KeyPoolError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    invalidate_cache(body.group)
    return {"sid": item.sid, "label": item.label, "enabled": item.enabled}


@app.patch("/api/admin/{uid}/keys")
def update_admin_key(
    uid: str,
    body: AdminKeyRequest,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, bool]:
    if not body.sid or body.enabled is None:
        raise HTTPException(status_code=422, detail="sid sareng enabled kedah dieusi.")
    try:
        set_key_enabled(
            body.group,
            request.app.state.firestore,
            request.app.state.secrets,
            body.sid,
            body.enabled,
        )
    except KeyPoolError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    invalidate_cache(body.group)
    return {"saved": True}


@app.delete("/api/admin/{uid}/keys")
def delete_admin_key(
    uid: str,
    body: AdminKeyRequest,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, bool]:
    if not body.sid:
        raise HTTPException(status_code=422, detail="sid kedah dieusi.")
    try:
        remove_key(
            body.group,
            request.app.state.firestore,
            request.app.state.secrets,
            body.sid,
        )
    except KeyPoolError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    invalidate_cache(body.group)
    return {"deleted": True}


@app.get("/api/admin/{uid}/models")
def admin_models(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, Any]:
    records = _key_records(request, "chat", admin=True)
    available = get_available_chat_models(records[0].key) if records else []
    settings = get_model_order(
        request.app.state.firestore,
        request.app.state.secrets,
        admin=True,
    )
    return {"settings": settings, "available": available}


@app.put("/api/admin/{uid}/models")
def update_admin_models(
    uid: str,
    body: ModelOrderRequest,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, bool]:
    try:
        save_model_order(
            request.app.state.firestore,
            body.mode,
            body.models,
        )
    except KeyPoolError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"saved": True}


@app.get("/api/admin/{uid}/runtime")
def admin_runtime(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, Any]:
    runtime = get_runtime_config(request.app.state.firestore)
    runtime.pop("settings_password_hash", None)
    return runtime


@app.put("/api/admin/{uid}/runtime")
def update_admin_runtime(
    uid: str,
    body: RuntimeRequest,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, bool]:
    changes = body.model_dump(exclude_none=True)
    try:
        update_runtime_config(request.app.state.firestore, **changes)
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"saved": True}


@app.put("/api/admin/{uid}/settings-password")
def update_settings_password(
    uid: str,
    body: SettingsPasswordRequest,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, bool]:
    if body.confirmation is not None and body.password != body.confirmation:
        raise HTTPException(status_code=422, detail="Konfirmasi sandi henteu sami.")
    try:
        save_settings_password_hash(
            request.app.state.firestore,
            hash_settings_password(body.password),
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"saved": True}


@app.get("/api/admin/{uid}/drive")
def drive_status(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, Any]:
    _refresh_index_after_sync(request)
    try:
        authorized = bool(load_cached_credentials())
        authorization_error = ""
    except ValueError as error:
        authorized = False
        authorization_error = str(error)
    return {
        "folder_id": request.app.state.folder_id,
        "authorized": authorized,
        "authorization_error": authorization_error,
        **request.app.state.manager.snapshot(),
    }


@app.post("/api/admin/{uid}/drive/oauth/start")
def start_drive_oauth(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, str]:
    try:
        flow, authorization_url, oauth_state = create_oauth_authorization()
    except (OSError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    with _oauth_lock:
        _oauth_flows[uid] = (flow, oauth_state, time.monotonic() + 600)
    return {"authorization_url": authorization_url, "state": oauth_state}


@app.post("/api/admin/{uid}/drive/oauth/callback")
def finish_drive_oauth(
    uid: str,
    body: OAuthCallbackRequest,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, bool]:
    with _oauth_lock:
        flow_data = _oauth_flows.pop(uid, None)
    if flow_data is None or flow_data[2] <= time.monotonic():
        raise HTTPException(status_code=410, detail="Izin Drive kadaluwarsa; mimitian deui.")
    try:
        save_oauth_callback(flow_data[0], body.callback_url, flow_data[1])
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"authorized": True}


@app.post("/api/admin/{uid}/drive/sync")
def start_drive_sync(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, Any]:
    records = _key_records(request, "indexing")
    if not records:
        raise HTTPException(status_code=503, detail="API key indexing teu sayogi.")
    if not request.app.state.folder_id:
        raise HTTPException(status_code=503, detail="GOOGLE_DRIVE_FOLDER_ID teu diatur.")
    started = request.app.state.manager.start_sync(
        request.app.state.folder_id,
        records[0].key,
        key_candidates=[record.key for record in records[1:]],
    )
    return {"started": started, **request.app.state.manager.snapshot()}


@app.post("/api/admin/{uid}/drive/{action}")
def manage_drive_sync(
    uid: str,
    action: Literal["pause", "resume"],
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    manager = request.app.state.manager
    (manager.pause if action == "pause" else manager.resume)()
    return manager.snapshot()


@app.post("/api/admin/{uid}/drive/retry/{file_id}")
def retry_drive_file(
    uid: str,
    file_id: str,
    request: Request,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, bool]:
    if not request.app.state.manager.retry_file(file_id):
        raise HTTPException(status_code=404, detail="File gagal teu kapendak.")
    return {"queued": True}


@app.post("/api/admin/{uid}/cache/clear")
def clear_admin_cache(
    uid: str, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, bool]:
    invalidate_cache()
    return {"cleared": True}


@app.get("/api/admin/{uid}/health")
def admin_health(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, Any]:
    flush_recent_errors(request.app.state.firestore)
    return {
        "firestore": firestore_status(),
        "writes": firestore_write_health(),
        "runs": recent_runs(),
        "admin_runs": recent_admin_menu_runs(),
        "models": router.snapshot(),
        "errors": get_admin_recent_errors(request.app.state.firestore),
    }


@app.post("/api/admin/{uid}/revoke-sessions")
def revoke_admin_sessions(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, bool]:
    try:
        revoke_all_admin_sessions(request.app.state.firestore)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    refreshed_epoch = get_admin_session_epoch(
        request.app.state.firestore,
        force_refresh=True,
    )
    if refreshed_epoch is None:
        raise HTTPException(status_code=503, detail="Epoch sesi teu tiasa dipariksa.")
    request.app.state.admin_epoch = refreshed_epoch
    return {"revoked": True}


@app.get("/api/admin/{uid}/users-without-name")
def preview_users_without_name(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> dict[str, Any]:
    try:
        uids = get_users_without_name(request.app.state.firestore)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"uids": uids, "count": len(uids)}


@app.delete("/api/admin/{uid}/users-without-name")
def remove_users_without_name(
    uid: str,
    request: Request,
    body: DeleteUsersRequest,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, int]:
    try:
        deleted, total_devices = delete_users_without_name_and_recount(
            request.app.state.firestore,
            [_device_uid(value) for value in body.confirmed_uids],
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"deleted": deleted, "total_devices": total_devices}


@app.get("/api/admin/{uid}/users.csv")
def export_users(
    uid: str, request: Request, _: dict[str, Any] = Depends(require_admin)
) -> PlainTextResponse:
    client = request.app.state.firestore
    users: list[dict[str, Any]] = []
    cursor: tuple[str, str] | None = None
    while True:
        page = get_admin_user_page(
            client,
            start_after=cursor,
            page_size=25,
        )
        users.extend(page.get("items", []))
        cursor = page.get("next_cursor")
        if cursor is None:
            break
    csv_text = export_admin_users_csv(users)
    return PlainTextResponse(
        csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="jh-users.csv"'},
    )

