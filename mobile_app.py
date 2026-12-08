"""Flet Android client for the JH Asisten AI FastAPI backend."""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import uuid
from typing import Any
from urllib.parse import quote

import flet as ft
import httpx
from PIL import Image, UnidentifiedImageError
from flet_audio_recorder import AudioEncoder, AudioRecorder


UID_STORAGE_KEY = "jh_asisten_device_uid"
ADMIN_STORAGE_KEY = "jh_adm"
API_STORAGE_KEY = "jh_asisten_api_url"
GUEST_STORAGE_KEY = "jh_asisten_guest_token"
MAX_IMAGE_COUNT = 4
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_MEDIA_BYTES = 10 * 1024 * 1024
THEME_COLORS = {
    "Biru": ("#DCEBFA", "#17324D", ft.ThemeMode.LIGHT),
    "Hejo": ("#FFFFFF", "#07564B", ft.ThemeMode.LIGHT),
    "Ungu": ("#EAE2F5", "#39294D", ft.ThemeMode.LIGHT),
    "Poék": ("#252A31", "#F2F4F7", ft.ThemeMode.DARK),
    "Krem": ("#F2EBDD", "#443A2D", ft.ThemeMode.LIGHT),
}
PAGE_BACKGROUNDS = {
    "Biru": "#F6F9FC",
    "Hejo": "#F3F8F5",
    "Ungu": "#F9F7FC",
    "Poék": "#121820",
    "Krem": "#FAF7F1",
}
FONT_FAMILIES = {
    "Default": None,
    "Serif": "serif",
    "Sans": "sans-serif",
    "Monospace": "monospace",
}
ADMIN_SECTIONS = (
    "Statistik",
    "Riwayat chat",
    "Pengguna",
    "Kualitas jawaban",
    "Pertanyaan sering",
    "Sinkron Drive",
    "Sandi Pengaturan",
    "API Key",
    "Urutan model",
    "Kontrol lain",
    "Kesehatan sistem",
)


def normalize_api_url(value: str) -> str:
    """Normalize a user-entered FastAPI origin."""
    url = value.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise ValueError("URL backend kedah dimimitian ku http:// atanapi https://.")
    if len(url) > 500:
        raise ValueError("URL backend panjang teuing.")
    return url


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def main(page: ft.Page) -> None:
    page.title = "JH Asisten AI"
    page.theme_mode = ft.ThemeMode.LIGHT
    page.padding = 14
    page.scroll = ft.ScrollMode.AUTO
    page.window_min_width = 330

    state: dict[str, Any] = {
        "uid": "",
        "api_url": "https://github.dev",
        "admin_token": "",
        "guest_token": "",
        "guest": False,
        "chat_id": uuid.uuid4().hex[:12],
        "messages": [],
        "history_stats": {},
        "saved_chats": [],
        "media": [],
        "screen": "Obrolan",
        "notice": "",
        "working": False,
        "settings_unlocked": False,
        "admin_section": "Statistik",
        "admin_data": None,
        "admin_user": None,
        "admin_chat_id": None,
        "custom_title": "JH Asisten AI",
        "custom_logo": "",
        "theme": "Hejo",
        "font": "Default",
        "api_key_override": "",
    }

    file_picker = ft.FilePicker(on_result=lambda event: read_selected_files(event))
    page.overlay.append(file_picker)
    recorder = AudioRecorder(
        audio_encoder=AudioEncoder.WAV,
        channels_num=1,
        sample_rate=16000,
    )
    page.overlay.append(recorder)
    state["recording_path"] = ""

    async def api(
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        admin: bool = False,
        guest: bool = False,
    ) -> Any:
        if not state["api_url"]:
            raise RuntimeError("Atur heula URL backend dina menu Pengaturan.")
        headers = {"X-Device-Uid": state["uid"]}
        if admin:
            if not state["admin_token"]:
                raise RuntimeError("Sesi admin teu kapendak; lebet deui.")
            headers["Authorization"] = f"Bearer {state['admin_token']}"
        if guest:
            if not state["guest_token"]:
                raise RuntimeError("Sesi tamu teu kapendak; lebet deui.")
            headers["X-Guest-Token"] = state["guest_token"]
        try:
            async with httpx.AsyncClient(
                base_url=state["api_url"],
                timeout=httpx.Timeout(220.0, connect=15.0),
            ) as client:
                response = await client.request(
                    method,
                    path,
                    json=payload,
                    headers=headers,
                )
        except httpx.RequestError as error:
            raise RuntimeError(
                f"Backend teu tiasa dihubungi ({type(error).__name__})."
            ) from error
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise RuntimeError(str(detail))
        if response.status_code == 204:
            return None
        if "text/csv" in response.headers.get("content-type", ""):
            return response.text
        return response.json()

    def show_notice(message: str, *, error: bool = False) -> None:
        state["notice"] = message
        state["notice_error"] = error

    async def refresh_bootstrap() -> None:
        if not state["api_url"]:
            render()
            return
        try:
            data = await api(
                "GET",
                f"/api/user/{state['uid']}/bootstrap"
                + ("?guest=true" if state["guest"] else ""),
                payload=None,
                guest=state["guest"],
            )
        except RuntimeError as error:
            show_notice(str(error), error=True)
            render()
            return
        state["chat_id"] = data["chat_id"]
        state["messages"] = data.get("messages", [])
        state["history_stats"] = data.get("history_stats", {})
        state["saved_chats"] = data.get("saved_chats", [])
        state["runtime"] = data.get("runtime", {})
        state["index_ready"] = data.get("index_ready", False)
        state["document_count"] = data.get("document_count", 0)
        if (
            not state["guest"]
            and not str(state["history_stats"].get("name", "")).strip()
            and state["screen"] in {"Obrolan", "Profil"}
        ):
            state["screen"] = "Profil"
        show_notice("")
        render()

    def box(content: ft.Control, *, padding: int = 12) -> ft.Container:
        surface, _, _ = THEME_COLORS.get(state["theme"], THEME_COLORS["Biru"])
        return ft.Container(
            content=content,
            padding=padding,
            border=ft.border.all(1, "#E2EBE6"),
            border_radius=18,
            bgcolor=surface,
            shadow=ft.BoxShadow(
                blur_radius=16,
                color="#14074B41",
                offset=ft.Offset(0, 5),
            ),
        )

    def label_value(label: str, value: Any) -> ft.Control:
        return ft.Column(
            [
                ft.Text(label, size=12, color="#536273"),
                ft.Text(str(value), size=18, weight=ft.FontWeight.BOLD),
            ],
            spacing=2,
        )

    def nav_button(name: str) -> ft.Control:
        return ft.OutlinedButton(
            name,
            on_click=lambda _: navigate(name),
            style=ft.ButtonStyle(
                bgcolor="#DCEBFA" if state["screen"] == name else None,
            ),
        )

    def navigate(name: str) -> None:
        if name == "Admin" and not state["admin_token"]:
            state["admin_nav_clicks"] = state.get("admin_nav_clicks", 0) + 1
            if state["admin_nav_clicks"] < 3:
                show_notice(
                    f"Menu admin dikonci. Klik {3 - state['admin_nav_clicks']} kali deui."
                )
                render()
                return
        state["screen"] = name
        state["notice"] = ""
        if name == "Riwayat" and not state["guest"]:
            page.run_task(load_saved_chats)
        if name == "Admin":
            page.run_task(ensure_admin)
        render()

    async def load_saved_chats() -> None:
        try:
            data = await api("GET", f"/api/user/{state['uid']}/saved-chats")
            state["saved_chats"] = data.get("items", [])
        except RuntimeError as error:
            show_notice(str(error), error=True)
        render()

    async def open_chat(chat_id: str) -> None:
        try:
            data = await api(
                "GET", f"/api/user/{state['uid']}/history/{chat_id}"
            )
        except RuntimeError as error:
            show_notice(str(error), error=True)
            render()
            return
        state["chat_id"] = chat_id
        state["messages"] = data.get("messages", [])
        state["history_stats"] = data.get("history_stats", {})
        state["screen"] = "Obrolan"
        render()

    def read_selected_files(event: ft.FilePickerResultEvent) -> None:
        if state.get("file_picker_mode") == "logo":
            state["file_picker_mode"] = ""
            if event.files:
                try:
                    selected = event.files[0]
                    if not selected.path:
                        raise ValueError("Jalur file henteu sayogi dina alat ieu.")
                    raw = Path(selected.path).read_bytes()
                    state["custom_logo"] = base64.b64encode(
                        _prepare_logo(raw)
                    ).decode("ascii")
                    page.run_task(
                        page.client_storage.set_async,
                        "jh_asisten_custom_logo",
                        state["custom_logo"],
                    )
                    show_notice("Logo disimpen dina alat ieu.")
                except (OSError, ValueError) as error:
                    show_notice(f"Logo teu tiasa dibaca: {error}", error=True)
            render()
            return
        if state.get("file_picker_mode") == "csv-save":
            state["file_picker_mode"] = ""
            if event.path and state.get("admin_csv"):
                try:
                    Path(event.path).write_text(state["admin_csv"], encoding="utf-8")
                    show_notice("CSV parantos disimpen.")
                except OSError as error:
                    show_notice(f"CSV teu tiasa disimpen: {error}", error=True)
            render()
            return
        if not event.files:
            return
        try:
            additions: list[dict[str, str]] = []
            existing_images = sum(item["type"] == "file" for item in state["media"])
            for selected in event.files:
                if not selected.path:
                    raise ValueError("Jalur file henteu sayogi dina alat ieu.")
                path = Path(selected.path)
                raw = path.read_bytes()
                mime_type = _mime_type(selected.name)
                kind = "audio" if mime_type.startswith("audio/") else "file"
                if kind == "file" and existing_images >= MAX_IMAGE_COUNT:
                    raise ValueError("Maksimal opat gambar kanggo hiji patarosan.")
                if kind == "file":
                    raw, mime_type = _prepare_image(raw)
                additions.append(
                    {
                        "type": kind,
                        "source_type": "base64",
                        "mime_type": mime_type,
                        "data": base64.b64encode(raw).decode("ascii"),
                    }
                )
                if kind == "file":
                    existing_images += 1
            if sum(
                len(base64.b64decode(item["data"]))
                for item in (*state["media"], *additions)
            ) > MAX_MEDIA_BYTES:
                raise ValueError("Total ukuran lampiran maksimal 10 MB.")
            state["media"].extend(additions)
            show_notice(f"{len(additions)} lampiran dipilih.")
        except (OSError, ValueError) as error:
            show_notice(f"Lampiran teu tiasa dibaca: {error}", error=True)
        render()

    def _mime_type(filename: str) -> str:
        suffix = Path(filename).suffix.casefold()
        return {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".m4a": "audio/mp4",
            ".aac": "audio/aac",
            ".ogg": "audio/ogg",
        }.get(suffix, "application/octet-stream")

    def _prepare_image(raw: bytes) -> tuple[bytes, str]:
        if not raw:
            raise ValueError("File gambar kosong.")
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Ukuran unggal gambar maksimal 5 MB.")
        try:
            with Image.open(BytesIO(raw)) as image:
                if image.format not in {"PNG", "JPEG", "WEBP"}:
                    raise ValueError("Gambar kedah PNG, JPG, atanapi WEBP.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Resolusi gambar ageung teuing.")
                image.thumbnail((1024, 1024))
                output = BytesIO()
                if "A" in image.getbands():
                    image.convert("RGBA").save(output, format="PNG", optimize=True)
                    return output.getvalue(), "image/png"
                image.convert("RGB").save(
                    output,
                    format="JPEG",
                    quality=85,
                    optimize=True,
                )
                return output.getvalue(), "image/jpeg"
        except (Image.DecompressionBombError, OSError, UnidentifiedImageError) as error:
            raise ValueError("File gambar teu tiasa dibaca.") from error

    def _prepare_logo(raw: bytes) -> bytes:
        if not raw:
            raise ValueError("File logo kosong.")
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Ukuran logo maksimal 5 MB.")
        try:
            with Image.open(BytesIO(raw)) as image:
                if image.format not in {"PNG", "JPEG", "WEBP"}:
                    raise ValueError("Logo kedah PNG, JPG, atanapi WEBP.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Resolusi logo ageung teuing.")
                image.thumbnail((512, 512))
                output = BytesIO()
                image.convert(
                    "RGBA" if "A" in image.getbands() else "RGB"
                ).save(output, format="PNG", optimize=True)
                return output.getvalue()
        except (Image.DecompressionBombError, OSError, UnidentifiedImageError) as error:
            raise ValueError("File logo teu tiasa dibaca.") from error

    async def start_recording(_: Any) -> None:
        if recorder.is_recording():
            return
        path = str(Path(tempfile.gettempdir()) / f"jh-audio-{uuid.uuid4().hex}.wav")
        try:
            started = await asyncio.to_thread(recorder.start_recording, path)
        except (RuntimeError, ValueError) as error:
            show_notice(f"Rekaman teu tiasa dimimitian: {error}", error=True)
        else:
            state["recording_path"] = path if started else ""
            show_notice("Ngarekam suanten..." if started else "Rekaman gagal dimimitian.", error=not started)
        render()

    async def stop_recording(_: Any) -> None:
        try:
            path = await asyncio.to_thread(recorder.stop_recording)
            if not path:
                path = state.get("recording_path", "")
            raw = Path(path).read_bytes() if path else b""
            if not raw:
                raise ValueError("File rekaman kosong.")
            if len(raw) + sum(
                len(base64.b64decode(item["data"])) for item in state["media"]
            ) > MAX_MEDIA_BYTES:
                raise ValueError("Total ukuran lampiran maksimal 10 MB.")
            state["media"].append(
                {
                    "type": "audio",
                    "source_type": "base64",
                    "mime_type": "audio/wav",
                    "data": base64.b64encode(raw).decode("ascii"),
                }
            )
            show_notice("Rekaman suanten siap dikirim.")
        except (OSError, ValueError, RuntimeError) as error:
            show_notice(f"Rekaman teu tiasa diprosés: {error}", error=True)
        state["recording_path"] = ""
        render()

    async def send_message(_=None) -> None:
        if state["working"]:
            return
        question = str(state.get("composer_value", "")).strip()
        if not question and not state["media"]:
            show_notice("Tulis patarosan atanapi lampirkeun gambar/suanten.", error=True)
            render()
            return
        if not state["guest"] and not str(
            state.get("history_stats", {}).get("name", "")
        ).strip():
            show_notice("Lebetkeun nami heula dina menu profil.", error=True)
            render()
            return
        state["working"] = True
        show_notice("Nuju muthola'ah patarosan sareng kitab...")
        render()
        previous_question = next(
            (
                str(message.get("content", ""))
                for message in reversed(state["messages"])
                if message.get("role") == "user"
            ),
            "",
        )
        payload = {
            "question": question,
            "media": list(state["media"]),
            "api_key_override": state["api_key_override"],
            "chat_id": state["chat_id"],
            "previous_question": previous_question[:300],
        }
        try:
            result = await api(
                "POST",
                f"/api/user/{state['uid']}/guest-chat"
                if state["guest"]
                else f"/api/user/{state['uid']}/chat",
                payload=payload,
                guest=state["guest"],
            )
            state["chat_id"] = result["chat_id"]
            state["messages"].extend(result.get("messages", []))
            state["media"] = []
            state["composer_value"] = ""
            response_error = result.get("error")
            if not state["guest"]:
                try:
                    loaded = await api(
                        "GET",
                        f"/api/user/{state['uid']}/history/{state['chat_id']}",
                    )
                    state["history_stats"] = loaded.get("history_stats", {})
                except RuntimeError as error:
                    history_error = (
                        f"Riwayat teu tiasa disingkronkeun: {error}"
                    )
                    response_error = (
                        f"{response_error}; {history_error}"
                        if response_error
                        else history_error
                    )
            if response_error:
                show_notice(str(response_error), error=True)
            else:
                show_notice("Jawaban parantos sayogi.")
        except RuntimeError as error:
            show_notice(str(error), error=True)
            if state["guest"] and "Sesi tamu" in str(error):
                state["guest_token"] = ""
                await page.client_storage.remove_async(GUEST_STORAGE_KEY)
                state["screen"] = "Profil"
        finally:
            state["working"] = False
            render()

    async def submit_feedback(
        message_index: int,
        rating: str,
        reason: str | None = None,
    ) -> None:
        messages = state["messages"]
        answer = messages[message_index]
        question = next(
            (
                str(item.get("content", ""))
                for item in reversed(messages[:message_index])
                if item.get("role") == "user"
            ),
            "",
        )
        try:
            await api(
                "POST",
                f"/api/user/{state['uid']}/feedback",
                payload={
                    "chat_id": state["chat_id"],
                    "answer_id": answer.get("answer_id", ""),
                    "question": question,
                    "answer": str(answer.get("content", "")),
                    "rating": rating,
                    "reason": reason,
                    "quality_metrics": answer.get("quality_metrics", {}),
                    "sources": answer.get("source_context", answer.get("sources", [])),
                },
            )
            answer["feedback_sent"] = True
            show_notice("Hatur nuhun kana eupan balikna.")
        except RuntimeError as error:
            show_notice(str(error), error=True)
        render()

    async def login_guest(code: str) -> None:
        try:
            result = await api(
                "POST",
                f"/api/session/{state['uid']}/guest",
                payload={"code": code},
            )
            state["guest_token"] = result["guest_token"]
            state["guest"] = True
            state["chat_id"] = uuid.uuid4().hex[:12]
            state["messages"] = []
            await page.client_storage.set_async(GUEST_STORAGE_KEY, state["guest_token"])
            await page.client_storage.set_async("jh_asisten_guest_mode", True)
            await refresh_bootstrap()
        except RuntimeError as error:
            show_notice(str(error), error=True)
            render()

    async def leave_guest() -> None:
        state["guest"] = False
        state["guest_token"] = ""
        state["messages"] = []
        await page.client_storage.remove_async(GUEST_STORAGE_KEY)
        await page.client_storage.remove_async("jh_asisten_guest_mode")
        await refresh_bootstrap()

    async def save_profile(name: str) -> None:
        try:
            result = await api(
                "POST",
                f"/api/user/{state['uid']}/profile",
                payload={"name": name},
            )
            state.setdefault("history_stats", {})["name"] = result["name"]
            await page.client_storage.set_async(
                "jh_asisten_user_name", result["name"]
            )
            show_notice("Nami pangguna parantos disimpen.")
            state["screen"] = "Obrolan"
            await refresh_bootstrap()
        except RuntimeError as error:
            show_notice(str(error), error=True)
            render()

    async def set_new_chat_name(name: str) -> None:
        if not state["messages"]:
            show_notice("Ajukan patarosan heula saméméh nyimpen paguneman.", error=True)
            render()
            return
        try:
            result = await api(
                "POST",
                f"/api/user/{state['uid']}/saved-chats",
                payload={"chat_id": state["chat_id"], "name": name},
            )
            state["saved_chats"] = result["items"]
            state["chat_id"] = uuid.uuid4().hex[:12]
            state["messages"] = []
            show_notice("Paguneman disimpen; obrolan anyar dibuka.")
            render()
        except RuntimeError as error:
            show_notice(str(error), error=True)
            render()

    async def delete_chat(chat_id: str) -> None:
        try:
            await api("DELETE", f"/api/user/{state['uid']}/history/{chat_id}")
            state["saved_chats"] = [
                item for item in state["saved_chats"] if item["chat_id"] != chat_id
            ]
            if state["chat_id"] == chat_id:
                state["chat_id"] = uuid.uuid4().hex[:12]
                state["messages"] = []
            show_notice("Paguneman dipupus.")
        except RuntimeError as error:
            show_notice(str(error), error=True)
        render()

    async def delete_all_history(_: Any) -> None:
        try:
            await api("DELETE", f"/api/user/{state['uid']}/history")
            state["messages"] = []
            state["saved_chats"] = []
            state["chat_id"] = uuid.uuid4().hex[:12]
            show_notice("Sadaya riwayat paguneman dipupus.")
        except RuntimeError as error:
            show_notice(str(error), error=True)
        render()

    async def clear_current_chat(_: Any) -> None:
        try:
            await api(
                "DELETE",
                f"/api/user/{state['uid']}/history/{state['chat_id']}",
            )
            state["messages"] = []
            state["chat_id"] = uuid.uuid4().hex[:12]
            show_notice("Obrolan aktif parantos diberesihan.")
        except RuntimeError as error:
            show_notice(str(error), error=True)
        render()

    async def verify_settings(code: str) -> None:
        try:
            result = await api(
                "POST",
                "/api/settings/verify",
                payload={"code": code},
            )
            state["settings_unlocked"] = result["valid"]
            show_notice(
                "Pangaturan dibuka." if result["valid"] else "Sandi salah.",
                error=not result["valid"],
            )
        except RuntimeError as error:
            show_notice(str(error), error=True)
        render()

    async def save_api_url(value: str) -> None:
        try:
            url = normalize_api_url(value)
            state["api_url"] = url
            await page.client_storage.set_async(API_STORAGE_KEY, url)
            show_notice("URL backend disimpen.")
            await refresh_bootstrap()
            return
        except ValueError as error:
            show_notice(str(error), error=True)
        render()

    async def login_admin(code: str) -> None:
        try:
            result = await api(
                "POST",
                f"/api/session/{state['uid']}/admin",
                payload={"code": code},
            )
            state["admin_token"] = result["token"]
            await page.client_storage.set_async(ADMIN_STORAGE_KEY, result["token"])
            state["screen"] = "Admin"
            state["admin_signed_in"] = True
            show_notice("Sesi admin parantos dibuka.")
            await load_admin_section()
        except RuntimeError as error:
            show_notice(str(error), error=True)
            render()

    async def leave_admin() -> None:
        state["admin_signed_in"] = False
        state["admin_token"] = ""
        state["screen"] = "Obrolan"
        await page.client_storage.remove_async(ADMIN_STORAGE_KEY)
        render()

    async def ensure_admin() -> None:
        if not state["admin_token"]:
            render()
            return
        try:
            await api(
                "GET",
                f"/api/session/{state['uid']}/admin",
                admin=True,
            )
            state["admin_signed_in"] = True
            await load_admin_section()
        except RuntimeError as error:
            if "Sesi admin" in str(error):
                state["admin_token"] = ""
                await page.client_storage.remove_async(ADMIN_STORAGE_KEY)
                state["admin_signed_in"] = False
            show_notice(str(error), error=True)
            render()

    async def load_admin_section() -> None:
        section = state["admin_section"]
        uid = state["uid"]
        paths = {
            "Statistik": ("GET", "overview"),
            "Pengguna": ("GET", "users"),
            "Kualitas jawaban": (
                "GET",
                "quality?filter_type="
                + quote(state.get("quality_filter", "Sadayana"))
                + "&filter_value="
                + quote(state.get("quality_filter_value", "")),
            ),
            "Pertanyaan sering": ("GET", "faq"),
            "API Key": ("GET", "keys"),
            "Urutan model": ("GET", "models"),
            "Kontrol lain": ("GET", "runtime"),
            "Sinkron Drive": ("GET", "drive"),
            "Kesehatan sistem": ("GET", "health"),
        }
        if section == "Sandi Pengaturan":
            state["admin_data"] = {}
            render()
            return
        if section == "Riwayat chat":
            state["admin_data"] = {}
            render()
            return
        method, endpoint = paths.get(section, ("GET", "overview"))
        try:
            data = await api(
                method,
                f"/api/admin/{uid}/{endpoint}",
                admin=True,
            )
            state["admin_data"] = data
            if section == "Pengguna":
                state["admin_users"] = data.get("items", [])
                state["admin_users_next_cursor"] = data.get("next_cursor")
            show_notice("")
        except RuntimeError as error:
            state["admin_data"] = None
            show_notice(str(error), error=True)
        render()

    async def admin_user_page(
        name_query: str = "",
        cursor: tuple[str, str] | None = None,
        append: bool = False,
    ) -> None:
        try:
            path = f"/api/admin/{state['uid']}/users"
            query: list[str] = []
            if name_query.strip():
                query.append(f"name_query={quote(name_query.strip(), safe='')}")
            if cursor:
                query.extend(
                    [
                        f"cursor_name={quote(cursor[0], safe='')}",
                        f"cursor_uid={quote(cursor[1], safe='')}",
                    ]
                )
            if query:
                path += "?" + "&".join(query)
            data = await api(
                "GET",
                path,
                admin=True,
            )
            state["admin_data"] = data
            matching_users = [
                item
                for item in data.get("items", [])
                if name_query.casefold() in item.get("name", "").casefold()
                or name_query.casefold() in item.get("short_id", "").casefold()
            ]
            state["admin_users"] = (
                [*state.get("admin_users", []), *matching_users]
                if append
                else matching_users
            )
            state["admin_users_next_cursor"] = data.get("next_cursor")
            state["admin_users_query"] = name_query
            render()
        except RuntimeError as error:
            show_notice(str(error), error=True)
            render()

    async def load_more_quality() -> None:
        data = state.get("admin_data") or {}
        cursor = data.get("next_cursor")
        if not cursor:
            return
        if isinstance(cursor, (tuple, list)):
            cursor_value = json.dumps(cursor, ensure_ascii=False)
        else:
            cursor_value = str(cursor)
        path = (
            f"/api/admin/{state['uid']}/quality?filter_type="
            f"{quote(state.get('quality_filter', 'Sadayana'), safe='')}"
            f"&filter_value={quote(state.get('quality_filter_value', ''), safe='')}"
            f"&cursor={quote(cursor_value, safe='')}"
        )
        try:
            next_page = await api("GET", path, admin=True)
            existing_reviews = data.get("reviews", {})
            state["admin_data"] = {
                **next_page,
                "items": [*data.get("items", []), *next_page.get("items", [])],
                "reviews": {
                    **existing_reviews,
                    **next_page.get("reviews", {}),
                },
            }
        except RuntimeError as error:
            show_notice(str(error), error=True)
        render()

    async def admin_user_chats(user_uid: str) -> None:
        try:
            state["admin_user"] = user_uid
            state["admin_chat_id"] = None
            state["admin_history"] = None
            data = await api(
                "GET",
                f"/api/admin/{state['uid']}/users/{user_uid}/chats",
                admin=True,
            )
            state["admin_chats"] = data.get("items", [])
            render()
        except RuntimeError as error:
            show_notice(str(error), error=True)
            render()

    async def admin_chat_history(chat_id: str, keyword: str = "") -> None:
        try:
            path = (
                f"/api/admin/{state['uid']}/users/{state['admin_user']}"
                f"/history/{chat_id}"
            )
            if keyword.strip():
                path += f"?keyword={quote(keyword.strip())}"
            data = await api(
                "GET",
                path,
                admin=True,
            )
            state["admin_chat_id"] = chat_id
            state["admin_chat_id"] = chat_id
            state["admin_history"] = data.get("items", [])
            render()
        except RuntimeError as error:
            show_notice(str(error), error=True)
            render()

    async def update_user_policy(
        user_uid: str,
        blocked: bool,
        daily_limit: int,
    ) -> None:
        try:
            await api(
                "PATCH",
                f"/api/admin/{state['uid']}/users/{user_uid}",
                admin=True,
                payload={
                    "blocked": blocked,
                    "daily_question_limit": daily_limit,
                },
            )
            show_notice("Kawijakan pangguna disimpen.")
        except RuntimeError as error:
            show_notice(str(error), error=True)
        await admin_user_page()

    async def admin_action(method: str, path: str, payload: dict[str, Any] | None = None) -> None:
        try:
            result = await api(
                method,
                path,
                admin=True,
                payload=payload,
            )
            state["admin_data"] = result
            show_notice("Parobihan parantos disimpen.")
            await load_admin_section()
        except RuntimeError as error:
            show_notice(str(error), error=True)
            render()

    def text_button(text: str, callback: Any) -> ft.Control:
        return ft.TextButton(text, on_click=callback)

    def _display_user_message(message: dict[str, Any], index: int) -> ft.Control:
        role = message.get("role", "assistant")
        is_user = role == "user"
        avatar = ft.CircleAvatar(
            content=ft.Text("A" if is_user else "JH", size=12, weight=ft.FontWeight.BOLD),
            bgcolor="#D3A64B" if is_user else "#07564B",
            color="#FFFFFF",
            radius=18,
        )
        inner: list[ft.Control] = [
            ft.Text(
                "Anjeun" if is_user else "JH Asisten AI",
                weight=ft.FontWeight.BOLD,
                color="#07564B",
            ),
            ft.Markdown(str(message.get("content", "")), selectable=True),
        ]
        for encoded in message.get("images", [])[:MAX_IMAGE_COUNT]:
            inner.append(ft.Image(src_base64=encoded, width=220, fit=ft.ImageFit.CONTAIN))
        audio = message.get("audio")
        if isinstance(audio, dict) and audio.get("data"):
            inner.append(ft.Text("🎙️ Rekaman suanten napel kana pesen."))
        if role == "assistant":
            sources = message.get("sources", [])
            if sources:
                inner.append(ft.Text(f"Sumber ({len(sources)})", weight=ft.FontWeight.BOLD))
                for source in sources:
                    source_name = source.get("name", "Dokumen")
                    source_url = source.get("url") or source.get("download_url", "")
                    inner.append(
                        ft.TextButton(
                            f"{source_name} · {source.get('location', '')}".strip(" ·"),
                            url=source_url or None,
                        )
                    )
            if not state["guest"] and message.get("answer_id") and not message.get("feedback_sent"):
                feedback_row: list[ft.Control] = [
                    ft.TextButton(
                        "Cocok",
                        on_click=lambda _, i=index: page.run_task(
                            submit_feedback, i, "cocok"
                        ),
                    ),
                    ft.TextButton(
                        "Teu cocok",
                        on_click=lambda _, i=index: show_negative_feedback(i),
                    ),
                ]
                inner.append(ft.Row(feedback_row, wrap=True))
            elif message.get("feedback_sent"):
                inner.append(ft.Text("Eupan balik parantos dikirim.", size=12))
        bubble = ft.Container(
            content=ft.Column(inner, spacing=8),
            width=max(180, min((page.width or 390) * 0.76, 360)),
            padding=14,
            border=ft.border.all(1, "#E2EBE6"),
            border_radius=18,
            bgcolor="#E6F3EC" if is_user else "#FFFFFF",
            shadow=ft.BoxShadow(
                blur_radius=12,
                color="#12074B41",
                offset=ft.Offset(0, 4),
            ),
        )
        return ft.Row(
            [bubble, avatar] if is_user else [avatar, bubble],
            alignment=(
                ft.MainAxisAlignment.END
                if is_user
                else ft.MainAxisAlignment.START
            ),
            vertical_alignment=ft.CrossAxisAlignment.START,
            spacing=8,
        )

    def show_negative_feedback(index: int) -> None:
        reasons = ["Kaluar tina kontéks", "Salah", "Teu lengkep"]
        page.dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text("Alesan eupan balik"),
            content=ft.Column(
                [
                    ft.TextButton(
                        reason,
                        on_click=lambda _, value=reason: page.run_task(
                            submit_feedback, index, "Teu cocok", value
                        ),
                    )
                    for reason in reasons
                ],
                tight=True,
            ),
            actions=[
                ft.TextButton("Batal", on_click=lambda _: close_dialog()),
            ],
        )
        page.dialog.open = True
        page.update()

    def close_dialog() -> None:
        if page.dialog:
            page.dialog.open = False
            page.update()

    def render_chat() -> list[ft.Control]:
        if not state["api_url"]:
            return [
                box(
                    ft.Column(
                        [
                            ft.Text("Sambungkeun backend FastAPI", size=20, weight=ft.FontWeight.BOLD),
                            ft.Text("Lebetkeun URL server dina menu Pangaturan."),
                            ft.ElevatedButton("Pangaturan", on_click=lambda _: navigate("Pangaturan")),
                        ],
                        spacing=8,
                    )
                )
            ]
            if state.get("admin_user") and state.get("admin_chat_id"):
                contents.append(
                    ft.Row(
                        [
                            keyword,
                            ft.ElevatedButton(
                                "Saring",
                                on_click=lambda _: page.run_task(
                                    admin_chat_history,
                                    state["admin_chat_id"],
                                    keyword.value or "",
                                ),
                            ),
                        ]
                    )
                )
        controls: list[ft.Control] = []
        runtime = state.get("runtime", {})
        announcement = runtime.get("announcement")
        if announcement:
            controls.append(box(ft.Text(str(announcement))))
        controls.extend(_display_user_message(message, index) for index, message in enumerate(state["messages"]))
        if not controls:
            controls.append(
                box(
                    ft.Column(
                        [
                            ft.Text("Assalamu'alaikum", size=20, weight=ft.FontWeight.BOLD),
                            ft.Text("Naroskeun perkawis eusina kitab anu sayogi dina Google Drive."),
                            ft.Text(
                                f"{state.get('document_count', 0)} dokumen · "
                                f"{'index siap' if state.get('index_ready') else 'index teu acan sayogi'}",
                                size=12,
                            ),
                        ]
                    )
                )
            )
        if state["media"]:
            controls.append(
                box(
                    ft.Row(
                        [
                            ft.Text(
                                f"Lampiran: {len(state['media'])} "
                                f"({sum(item['type'] == 'file' for item in state['media'])} gambar)"
                            ),
                            ft.TextButton("Hapus lampiran", on_click=lambda _: clear_media()),
                        ],
                        wrap=True,
                    )
                )
            )
        if state["working"]:
            controls.append(ft.ProgressRing())
        composer = ft.TextField(
            label="Taroskeun ka JH Asisten",
            value=state.get("composer_value", ""),
            multiline=True,
            min_lines=1,
            max_lines=5,
            expand=True,
            on_change=lambda event: state.__setitem__("composer_value", event.control.value),
            on_submit=lambda _: page.run_task(send_message),
        )
        state["composer_control"] = composer
        controls.append(
            ft.Row(
                [
                    composer,
                    ft.ElevatedButton("Kirim", on_click=lambda _: page.run_task(send_message)),
                ],
                vertical_alignment=ft.CrossAxisAlignment.END,
            )
        )
        controls.append(
            ft.Row(
                [
                    ft.OutlinedButton(
                        "Pilih gambar",
                        on_click=lambda _: file_picker.pick_files(
                            allow_multiple=True,
                            file_type=ft.FilePickerFileType.IMAGE,
                            allowed_extensions=["png", "jpg", "jpeg", "webp"],
                        ),
                    ),
                    ft.OutlinedButton(
                        "Lampirkeun audio",
                        on_click=lambda _: file_picker.pick_files(
                            allow_multiple=False,
                            file_type=ft.FilePickerFileType.AUDIO,
                            allowed_extensions=["wav", "mp3", "m4a", "aac", "ogg"],
                        ),
                    ),
                    ft.OutlinedButton(
                        "Rekam",
                        on_click=lambda _: page.run_task(start_recording, _),
                    )
                    if not state.get("recording_path")
                    else ft.OutlinedButton(
                        "Eureun rekam",
                        on_click=lambda _: page.run_task(stop_recording, _),
                    ),
                ],
                wrap=True,
            )
        )
        if state["guest"]:
            controls.append(
                ft.TextButton("Tutup mode tamu", on_click=lambda _: page.run_task(leave_guest))
            )
        elif state["messages"]:
            controls.append(
                ft.TextButton(
                    "Beresihan obrolan aktif",
                    on_click=lambda _: confirm_action(
                        "Beresihan obrolan aktif ieu?",
                        lambda: page.run_task(clear_current_chat, None),
                    ),
                )
            )
        return controls

    def clear_media() -> None:
        state["media"] = []
        show_notice("Lampiran dipiceun.")
        render()

    def render_profile() -> list[ft.Control]:
        code = ft.TextField(label="Sandi mode tamu", password=True, can_reveal_password=True)
        name = ft.TextField(
            label="Nami pangguna",
            max_length=30,
            value=str(
                state.get("history_stats", {}).get("name")
                or state.get("pending_user_name", "")
            ),
        )
        runtime = state.get("runtime", {})
        contents: list[ft.Control] = [
            box(
                ft.Column(
                    [
                        ft.Text("Profil pangguna", size=20, weight=ft.FontWeight.BOLD),
                        ft.Text("Nami disingkronkeun ka Firebase nalika disimpen."),
                        name,
                        ft.ElevatedButton(
                            "Simpen nami",
                            on_click=lambda _: page.run_task(save_profile, name.value or ""),
                        ),
                    ],
                    spacing=10,
                )
            )
        ]
        if state["guest"]:
            contents.append(
                ft.ElevatedButton(
                    "Tutup mode tamu",
                    on_click=lambda _: page.run_task(leave_guest),
                )
            )
        else:
            contents.append(
                box(
                    ft.Column(
                        [
                            ft.Text("Mode tamu", size=18, weight=ft.FontWeight.BOLD),
                            ft.Text(
                                "Mode darurat dibuka."
                                if runtime.get("guest_emergency_enabled")
                                else "Lebetkeun sandi tamu anu disayogikeun ku admin."
                            ),
                            code,
                            ft.ElevatedButton(
                                "Buka mode tamu",
                                on_click=lambda _: page.run_task(login_guest, code.value or ""),
                            ),
                        ],
                        spacing=8,
                    )
                )
            )
        return contents

    def render_access_gate() -> list[ft.Control]:
        name = ft.TextField(
            label="Nami pangguna",
            max_length=30,
            value=str(state.get("history_stats", {}).get("name", "")),
            on_change=lambda event: state.__setitem__(
                "pending_user_name", event.control.value
            ),
        )
        code = ft.TextField(
            label="Sandi mode tamu",
            password=True,
            can_reveal_password=True,
        )
        runtime = state.get("runtime", {})
        guest_emergency = bool(runtime.get("guest_emergency_enabled"))
        contents: list[ft.Control] = [
            box(
                ft.Column(
                    [
                        ft.Text(
                            "Sampurasun!",
                            size=25,
                            weight=ft.FontWeight.BOLD,
                            color="#07564B",
                        ),
                        ft.Text(
                            "Mangga lebetkeun nami pangguna sateuacan ngamimitian paguneman."
                        ),
                        ft.Text(
                            "Nami dipaké supados gampil dipaluruh upami aya kasalahan "
                            "atanapi pamundut bantosan. Cekap nami panggilan.",
                            color="#536273",
                        ),
                        name,
                        ft.ElevatedButton(
                            "Simpen nami sareng teraskeun",
                            on_click=lambda _: page.run_task(
                                save_profile, name.value or ""
                            ),
                            style=ft.ButtonStyle(
                                bgcolor="#07564B",
                                color="#FFFFFF",
                            ),
                            expand=True,
                        ),
                    ],
                    spacing=12,
                ),
                padding=20,
            ),
            box(
                ft.Column(
                    [
                        ft.Text(
                            "Atanapi lebet salaku tamu",
                            size=18,
                            weight=ft.FontWeight.BOLD,
                            color="#07564B",
                        ),
                        ft.Text(
                            "Mode tamu diwatesanan; riwayat paguneman moal disimpen.",
                            color="#765B25",
                        ),
                        ft.Text(
                            "Mode darurat nuju dibuka."
                            if guest_emergency
                            else "Lebetkeun sandi mode tamu anu dipasihkeun ku admin."
                        ),
                        *([] if guest_emergency else [code]),
                        ft.ElevatedButton(
                            "Buka mode tamu",
                            on_click=lambda _: page.run_task(
                                login_guest,
                                "" if guest_emergency else (code.value or ""),
                            ),
                            style=ft.ButtonStyle(
                                bgcolor="#D3A64B",
                                color="#17251F",
                            ),
                            expand=True,
                        ),
                    ],
                    spacing=10,
                ),
                padding=20,
            ),
        ]
        if not state["api_url"]:
            api_url = ft.TextField(
                label="URL backend FastAPI",
                value=state.get("api_url", ""),
            )
            contents.append(
                box(
                    ft.Column(
                        [
                            ft.Text("Sambungkeun heula ka backend"),
                            api_url,
                            ft.ElevatedButton(
                                "Simpen URL backend",
                                on_click=lambda _: page.run_task(
                                    save_api_url, api_url.value or ""
                                ),
                            ),
                        ],
                        spacing=8,
                    )
                )
            )
        return contents

    def render_history() -> list[ft.Control]:
        if state["guest"]:
            return [ft.Text("Mode tamu: riwayat paguneman teu disimpen.")]
        saved = ft.TextField(
            label="Ngaran riwayat paguneman",
            max_length=60,
        )
        contents: list[ft.Control] = [
            ft.Text("Riwayat Paguneman", size=20, weight=ft.FontWeight.BOLD),
            ft.Text(
                f"Nami: {state.get('history_stats', {}).get('name') or 'teu acan dieusi'}"
            ),
            saved,
            ft.ElevatedButton(
                "Simpen paguneman ieu, buka nu anyar",
                on_click=lambda _: page.run_task(set_new_chat_name, saved.value or ""),
                disabled=not state["messages"],
            ),
            ft.Divider(),
        ]
        contents.extend(
            box(
                ft.Column(
                    [
                        ft.Text(item.get("name", "")),
                        ft.Row(
                            [
                                ft.TextButton(
                                    "Buka",
                                    on_click=lambda _, chat_id=item["chat_id"]: page.run_task(
                                        open_chat, chat_id
                                    ),
                                ),
                                ft.TextButton(
                                    "Pupus",
                                    on_click=lambda _, chat_id=item["chat_id"]: confirm_delete_chat(chat_id),
                                ),
                            ]
                        ),
                    ]
                )
            )
            for item in state["saved_chats"]
        )
        contents.append(
            ft.ElevatedButton(
                "Pupus sadaya riwayat",
                on_click=lambda _: confirm_action(
                    "Pupus sadaya riwayat paguneman?",
                    lambda: page.run_task(delete_all_history, None),
                ),
            )
        )
        return contents

    def confirm_action(title: str, action: Any) -> None:
        page.dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text(title),
            actions=[
                ft.TextButton("Batal", on_click=lambda _: close_dialog()),
                ft.TextButton("Konfirmasi", on_click=lambda _: (close_dialog(), action())),
            ],
        )
        page.dialog.open = True
        page.update()

    def confirm_delete_chat(chat_id: str) -> None:
        confirm_action("Pupus paguneman ieu?", lambda: page.run_task(delete_chat, chat_id))

    def render_settings() -> list[ft.Control]:
        url_field = ft.TextField(label="URL backend FastAPI", value=state["api_url"])
        controls: list[ft.Control] = [
            ft.Text("Pangaturan", size=20, weight=ft.FontWeight.BOLD),
            box(
                ft.Column(
                    [
                        url_field,
                        ft.ElevatedButton(
                            "Simpen URL backend",
                            on_click=lambda _: page.run_task(save_api_url, url_field.value or ""),
                        ),
                        ft.Text("URL disimpen dina page.client_storage alat ieu."),
                    ],
                    spacing=8,
                )
            ),
            box(
                ft.Column(
                    [
                        ft.Text("Profil", weight=ft.FontWeight.BOLD),
                        ft.TextField(
                            label="Ganti nami",
                            value=str(state.get("history_stats", {}).get("name", "")),
                            max_length=30,
                            on_change=lambda event: state.__setitem__(
                                "rename_value", event.control.value
                            ),
                        ),
                        ft.ElevatedButton(
                            "Simpen nami",
                            on_click=lambda _: page.run_task(
                                save_profile, state.get("rename_value", state.get("history_stats", {}).get("name", ""))
                            ),
                        ),
                    ],
                    spacing=8,
                )
            ),
        ]
        if not state["settings_unlocked"]:
            password = ft.TextField(
                label="Kata sandi pengaturan",
                password=True,
                can_reveal_password=True,
            )
            controls.append(
                box(
                    ft.Column(
                        [
                            password,
                            ft.ElevatedButton(
                                "Buka pangaturan instan",
                                on_click=lambda _: page.run_task(
                                    verify_settings, password.value or ""
                                ),
                            ),
                        ],
                        spacing=8,
                    )
                )
            )
            return controls

        title_field = ft.TextField(
            label="Nami aplikasi",
            value=state["custom_title"],
            on_change=lambda event: state.__setitem__(
                "custom_title", event.control.value
            ),
        )
        key_field = ft.TextField(
            label="API key chat khusus sesi",
            password=True,
            can_reveal_password=True,
            value=state["api_key_override"],
        )
        theme_names = ["Biru", "Hejo", "Ungu", "Poék", "Krem"]
        font_names = ["Default", "Serif", "Sans", "Monospace"]
        controls.extend(
            [
                box(
                    ft.Column(
                        [
                            title_field,
                            ft.Row(
                                [
                                    ft.Dropdown(
                                        label="Warna aplikasi",
                                        value=state["theme"],
                                        options=[ft.dropdown.Option(item) for item in theme_names],
                                        on_change=lambda event: state.__setitem__(
                                            "theme", event.control.value
                                        ),
                                        expand=True,
                                    ),
                                    ft.Dropdown(
                                        label="Gaya tulisan",
                                        value=state["font"],
                                        options=[ft.dropdown.Option(item) for item in font_names],
                                        on_change=lambda event: state.__setitem__(
                                            "font", event.control.value
                                        ),
                                        expand=True,
                                    ),
                                ],
                            ),
                            ft.ElevatedButton(
                                "Simpen tampilan",
                                on_click=lambda _: page.run_task(save_appearance),
                            ),
                            ft.Row(
                                [
                                    ft.ElevatedButton(
                                        "Pilih logo",
                                        on_click=lambda _: (
                                            state.__setitem__("file_picker_mode", "logo"),
                                            file_picker.pick_files(
                                                allow_multiple=False,
                                                file_type=ft.FilePickerFileType.IMAGE,
                                                allowed_extensions=[
                                                    "png",
                                                    "jpg",
                                                    "jpeg",
                                                    "webp",
                                                ],
                                            ),
                                        ),
                                    ),
                                    ft.TextButton(
                                        "Hapus logo",
                                        disabled=not state.get("custom_logo"),
                                        on_click=lambda _: page.run_task(remove_custom_logo),
                                    ),
                                ],
                                wrap=True,
                            ),
                        ],
                        spacing=8,
                    )
                ),
                box(
                    ft.Column(
                        [
                            key_field,
                            ft.Text(
                                "Key khusus ngan dipaké pikeun chat sesi ieu; henteu dikirim ka index atanapi admin."
                            ),
                            ft.Row(
                                [
                                    ft.ElevatedButton(
                                        "Gunakeun API key sesi",
                                        on_click=lambda _: (state.__setitem__("api_key_override", key_field.value or ""), show_notice("Key sesi dianggo."), render()),
                                    ),
                                    ft.TextButton(
                                        "Balik ka key server",
                                        on_click=lambda _: (state.__setitem__("api_key_override", ""), render()),
                                    ),
                                ],
                                wrap=True,
                            ),
                        ],
                        spacing=8,
                    )
                ),
            ]
        )
        return controls

    async def save_appearance() -> None:
        state["custom_title"] = state.get("custom_title", "JH Asisten AI").strip() or "JH Asisten AI"
        for key in ("custom_title", "theme", "font"):
            await page.client_storage.set_async(f"jh_asisten_{key}", state[key])
        show_notice("Tampilan disimpen dina alat ieu.")
        render()

    def render_admin() -> list[ft.Control]:
        if not state.get("admin_signed_in"):
            code = ft.TextField(label="Kode admin", password=True, can_reveal_password=True)
            return [
                box(
                    ft.Column(
                        [
                            ft.Text("Login dashboard admin", size=20, weight=ft.FontWeight.BOLD),
                            code,
                            ft.ElevatedButton(
                                "Lebet",
                                on_click=lambda _: page.run_task(login_admin, code.value or ""),
                            ),
                        ],
                        spacing=10,
                    )
                )
            ]
        section_picker = ft.Dropdown(
            label="Menu dashboard",
            value=state["admin_section"],
            options=[ft.dropdown.Option(item) for item in ADMIN_SECTIONS],
            on_change=lambda event: select_admin_section(event.control.value),
        )
        controls: list[ft.Control] = [
            ft.Row(
                [
                    ft.Text("Dashboard Admin", size=20, weight=ft.FontWeight.BOLD, expand=True),
                    ft.TextButton(
                        "Keluar",
                            on_click=lambda _: page.run_task(leave_admin),
                    ),
                ]
            ),
            section_picker,
        ]
        controls.extend(render_admin_section())
        return controls

    def select_admin_section(section: str | None) -> None:
        if section not in ADMIN_SECTIONS:
            return
        state["admin_section"] = section
        state["admin_data"] = None
        page.run_task(load_admin_section)

    def render_admin_section() -> list[ft.Control]:
        section = state["admin_section"]
        data = state.get("admin_data")
        if section == "Riwayat chat":
            return render_admin_history()
        if section == "Pengguna":
            return render_admin_users()
        if section == "Kualitas jawaban":
            return render_admin_quality()
        if section == "Pertanyaan sering":
            return render_admin_faq()
        if section == "API Key":
            return render_admin_keys()
        if section == "Urutan model":
            return render_admin_models()
        if section == "Sinkron Drive":
            return render_admin_drive()
        if section == "Sandi Pengaturan":
            return render_admin_settings_password()
        if section == "Kontrol lain":
            return render_admin_controls()
        if section == "Kesehatan sistem":
            return [
                ft.ElevatedButton(
                    "Segarkan",
                    on_click=lambda _: page.run_task(load_admin_section),
                ),
                box(ft.Text(_json_text(data or "Ngamuat..."), selectable=True)),
            ]
        if section == "Statistik":
            stats = (data or {}).get("statistics", {})
            quality = (data or {}).get("quality", {})
            daily = stats.get("daily_questions", [])
            chart_groups = [
                ft.BarChartGroup(
                    x=index,
                    bar_rods=[
                        ft.BarChartRod(
                            from_y=0,
                            to_y=max(0, _safe_int(str(item.get("questions", 0)))),
                            color="#3B82C4",
                            width=8,
                            tooltip=f"Patarosan: {item.get('questions', 0)}",
                        ),
                        ft.BarChartRod(
                            from_y=0,
                            to_y=max(0, _safe_int(str(item.get("guest_questions", 0)))),
                            color="#8ABF91",
                            width=8,
                            tooltip=f"Tamu: {item.get('guest_questions', 0)}",
                        ),
                    ],
                    bars_space=2,
                )
                for index, item in enumerate(daily)
            ]
            day_labels = [
                ft.ChartAxisLabel(
                    value=index,
                    label=ft.Text(str(item.get("day", ""))[-2:], size=9),
                )
                for index, item in enumerate(daily)
                if index % 4 == 0 or index == len(daily) - 1
            ]
            chart = (
                ft.BarChart(
                    bar_groups=chart_groups,
                    groups_space=5,
                    max_y=max(
                        1,
                        max(
                            (
                                _safe_int(str(item.get("questions", 0)))
                                + _safe_int(str(item.get("guest_questions", 0)))
                                for item in daily
                            ),
                            default=0,
                        ),
                    ),
                    bottom_axis=ft.ChartAxis(labels=day_labels, labels_size=26),
                    left_axis=ft.ChartAxis(labels_size=28),
                    horizontal_grid_lines=ft.ChartGridLines(
                        interval=max(
                            1,
                            max(
                                (
                                    _safe_int(str(item.get("questions", 0)))
                                    + _safe_int(str(item.get("guest_questions", 0)))
                                    for item in daily
                                ),
                                default=1,
                            )
                            // 4,
                        ),
                        color="#D7DEE8",
                    ),
                    width=360,
                    height=230,
                )
                if chart_groups
                else ft.Text("Can data patarosan harian.")
            )
            return [
                ft.Row(
                    [
                        label_value("Total perangkat", stats.get("total_devices", 0)),
                        label_value("Aktif sajam", stats.get("active_last_hour", 0)),
                        label_value("Unik dinten ieu", stats.get("unique_today", 0)),
                        label_value("Unik 7 dinten", stats.get("unique_7_days", 0)),
                    ],
                    wrap=True,
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                ),
                ft.Text(str(stats.get("active_window_label", "")), size=12),
                box(
                    ft.Column(
                        [
                            ft.Text("Patarosan harian", weight=ft.FontWeight.BOLD),
                            chart,
                            ft.Row(
                                [
                                    ft.Text("Pamaké", color="#3B82C4"),
                                    ft.Text("Tamu", color="#54845A"),
                                ]
                            ),
                        ]
                    )
                ),
                box(
                    ft.Column(
                        [
                            ft.Text("Kualitas jawaban", weight=ft.FontWeight.BOLD),
                            ft.Text(_json_text(quality), selectable=True),
                        ]
                    )
                ),
            ]
        return [box(ft.Text(_json_text(data or "Ngamuat..."), selectable=True))]

    def render_admin_history() -> list[ft.Control]:
        search = ft.TextField(label="Cari pangguna dumasar nami")
        keyword = ft.TextField(label="Saring eusi paguneman")
        contents: list[ft.Control] = [
            ft.Row(
                [
                    search,
                    ft.ElevatedButton(
                        "Cari",
                        on_click=lambda _: page.run_task(
                            admin_user_page, search.value or ""
                        ),
                    ),
                ]
            )
        ]
        users = state.get("admin_users", [])
        contents.extend(
            ft.TextButton(
                f"{item.get('name') or 'Tanpa nama'} · {item.get('short_id')} · {item.get('total_questions')} pertanyaan",
                on_click=lambda _, user_uid=item["uid"]: page.run_task(
                    admin_user_chats, user_uid
                ),
            )
            for item in users
        )
        next_cursor = state.get("admin_users_next_cursor")
        if next_cursor:
            contents.append(
                ft.ElevatedButton(
                    "Pangguna salajengna",
                    on_click=lambda _: page.run_task(
                        admin_user_page,
                        state.get("admin_users_query", ""),
                        tuple(next_cursor),
                        True,
                    ),
                )
            )
        contents.extend(
            ft.TextButton(
                f"Paguneman · {item.get('short_id', item.get('chat_id', '')[:8])}",
                on_click=lambda _, chat_id=item["chat_id"]: page.run_task(
                    admin_chat_history, chat_id
                ),
            )
            for item in state.get("admin_chats", [])
        )
        contents.extend(
            box(ft.Text(_json_text(state.get("admin_history", [])), selectable=True))
            for _ in [0]
            if state.get("admin_history") is not None
        )
        return contents

    def render_admin_users() -> list[ft.Control]:
        data = state.get("admin_data") or {}
        selected = state.get("selected_admin_user")
        query = ft.TextField(
            label="Saring dumasar nami",
            value=state.get("admin_users_query", ""),
        )
        controls: list[ft.Control] = [
            ft.Row(
                [
                    query,
                    ft.ElevatedButton(
                        "Cari",
                        on_click=lambda _: page.run_task(
                            admin_user_page,
                            query.value or "",
                        ),
                    ),
                ]
            ),
            ft.ElevatedButton(
                "Segarkan daptar",
                on_click=lambda _: page.run_task(admin_user_page, ""),
            )
        ]
        controls.extend(
            ft.TextButton(
                f"{item.get('name') or 'Tanpa nama'} · {item.get('short_id')} · "
                f"{'diblokir' if item.get('blocked') else 'aktif'}",
                on_click=lambda _, row=item: (
                    state.__setitem__("selected_admin_user", row),
                    render(),
                ),
            )
            for item in state.get("admin_users", data.get("items", []))
        )
        next_cursor = state.get("admin_users_next_cursor")
        if next_cursor:
            controls.append(
                ft.ElevatedButton(
                    "Pangguna salajengna",
                    on_click=lambda _: page.run_task(
                        admin_user_page,
                        state.get("admin_users_query", ""),
                        tuple(next_cursor),
                        True,
                    ),
                )
            )
        if selected:
            blocked = ft.Checkbox(
                label="Diblokir",
                value=bool(selected.get("blocked", False)),
            )
            daily = ft.TextField(
                label="Batas harian (0 = tanpa batas)",
                value=str(selected.get("daily_question_limit", 0)),
                keyboard_type=ft.KeyboardType.NUMBER,
            )
            controls.append(
                box(
                    ft.Column(
                        [
                            ft.Text(f"{selected.get('name')} · {selected.get('uid')}"),
                            blocked,
                            daily,
                            ft.ElevatedButton(
                                "Simpen kawijakan",
                                on_click=lambda _: page.run_task(
                                    update_user_policy,
                                    selected["uid"],
                                    bool(blocked.value),
                                    _safe_int(daily.value),
                                ),
                            ),
                        ],
                        spacing=8,
                    )
                )
            )
        contents = [ft.Column(controls, spacing=8, scroll=ft.ScrollMode.AUTO)]
        return contents

    def render_admin_quality() -> list[ft.Control]:
        data = state.get("admin_data") or {}
        filters = (
            "Sadayana",
            "Teu cocok",
            "Tanpa sumber",
            "Fallback tanpa AI",
            "Per model",
            "Per nama",
        )
        filter_type = ft.Dropdown(
            label="Saring eupan balik",
            value=state.get("quality_filter", "Sadayana"),
            options=[ft.dropdown.Option(value) for value in filters],
            on_change=lambda event: (
                state.__setitem__("quality_filter", event.control.value),
                render(),
            ),
        )
        filter_value = ft.TextField(
            label="Modél atanapi nami",
            value=state.get("quality_filter_value", ""),
            visible=filter_type.value in {"Per model", "Per nama"},
            on_change=lambda event: state.__setitem__(
                "quality_filter_value", event.control.value
            ),
        )
        controls: list[ft.Control] = [
            ft.Row(
                [
                    filter_type,
                    filter_value,
                    ft.ElevatedButton(
                        "Terapkeun",
                        on_click=lambda _: page.run_task(load_admin_section),
                    ),
                ],
                wrap=True,
            ),
            ft.Text(_json_text(data.get("summary", {})), selectable=True),
            ft.ElevatedButton(
                "Peunteun ku AI",
                on_click=lambda _: page.run_task(
                    admin_action,
                    "POST",
                    f"/api/admin/{state['uid']}/quality/evaluate",
                ),
            ),
        ]
        for item in data.get("items", []):
            answer_id = item.get("answer_id", "")
            label = ft.Dropdown(
                label="Label tinjauan",
                options=[
                    ft.dropdown.Option(value)
                    for value in ("Sesuai", "Kaluar kontéks", "Salah", "Perlu sumber")
                ],
                value=(data.get("reviews", {}).get(answer_id, {}) or {}).get("label"),
            )
            controls.append(
                box(
                    ft.Column(
                        [
                            ft.Text(f"{item.get('name', '')} · {item.get('rating', '')}"),
                            ft.Text(f"Patarosan: {item.get('question', '')}"),
                            ft.Text(f"Jawaban: {item.get('answer', '')}"),
                            label,
                            ft.ElevatedButton(
                                "Simpen label",
                                on_click=lambda _, a=answer_id, c=label: page.run_task(
                                    admin_action,
                                    "PUT",
                                    f"/api/admin/{state['uid']}/quality/reviews",
                                    {"reviews": [{"answer_id": a, "label": c.value or ""}]},
                                ),
                            ),
                        ],
                        spacing=7,
                    )
                )
            )
        if data.get("next_cursor"):
            controls.append(
                ft.ElevatedButton(
                    "Eupan balik salajengna",
                    on_click=lambda _: page.run_task(load_more_quality),
                )
            )
        return controls

    def render_admin_faq() -> list[ft.Control]:
        data = state.get("admin_data") or {}
        return [
            ft.ElevatedButton(
                "Rangkum ku AI",
                on_click=lambda _: page.run_task(
                    admin_action,
                    "POST",
                    f"/api/admin/{state['uid']}/faq/summary",
                ),
            ),
            ft.Text(data.get("summary", "")),
            box(ft.Text(_json_text(data.get("items", [])), selectable=True)),
        ]

    def render_admin_keys() -> list[ft.Control]:
        data = state.get("admin_data") or {}
        group_field = ft.Dropdown(
            label="Kelompok",
            value=state.get("admin_key_group", "chat"),
            options=[ft.dropdown.Option(value) for value in ("chat", "indexing", "admin")],
            on_change=lambda event: (
                state.__setitem__("admin_key_group", event.control.value),
                render(),
            ),
        )
        label = ft.TextField(label="Label key")
        key = ft.TextField(label="API key", password=True, can_reveal_password=True)
        controls: list[ft.Control] = [
            ft.Row(
                [
                    group_field,
                    ft.ElevatedButton(
                        "Segarkan",
                        on_click=lambda _: page.run_task(load_admin_section),
                    ),
                ]
            ),
            box(
                ft.Column(
                    [
                        label,
                        key,
                        ft.ElevatedButton(
                            "Tambah key",
                            on_click=lambda _: page.run_task(
                                admin_action,
                                "POST",
                                f"/api/admin/{state['uid']}/keys",
                                {
                                    "group": group_field.value or "chat",
                                    "label": label.value or "",
                                    "key": key.value or "",
                                },
                            ),
                        ),
                    ],
                    spacing=8,
                )
            ),
        ]
        for selected_group in ("chat", "indexing", "admin"):
            if selected_group != group_field.value:
                continue
            controls.extend(
                box(
                    ft.Column(
                        [
                            ft.Text(f"{item.get('label')} · {item.get('masked')} · {item.get('status')}"),
                            ft.Row(
                                [
                                    ft.TextButton(
                                        "Nonaktifkeun" if item.get("enabled") else "Aktipkeun",
                                        on_click=lambda _, row=item: page.run_task(
                                            admin_action,
                                            "PATCH",
                                            f"/api/admin/{state['uid']}/keys",
                                            {
                                                "group": selected_group,
                                                "sid": row["sid"],
                                                "enabled": not row.get("enabled", False),
                                            },
                                        ),
                                    ),
                                    ft.TextButton(
                                        "Pupus",
                                        on_click=lambda _, row=item: confirm_action(
                                            "Pupus API key ieu?",
                                            lambda: page.run_task(
                                                admin_action,
                                                "DELETE",
                                                f"/api/admin/{state['uid']}/keys",
                                                {"group": selected_group, "sid": row["sid"]},
                                            ),
                                        ),
                                    ),
                                ]
                            ),
                        ]
                    )
                )
                for item in data.get(selected_group, [])
            )
        return controls

    def render_admin_models() -> list[ft.Control]:
        data = state.get("admin_data") or {}
        settings = data.get("settings", {})
        models = data.get("available", [])
        configured_order = [
            name for name in settings.get("models", []) if name in models
        ]
        if "model_order" not in state:
            state["model_order"] = [
                *configured_order,
                *(name for name in models if name not in configured_order),
            ]
        if "model_selection" not in state:
            state["model_selection"] = configured_order.copy()
        if "model_mode" not in state:
            state["model_mode"] = settings.get("mode", "automatic")
        selected = set(state["model_selection"])
        configured_order = [
            name for name in state["model_order"] if name in selected
        ]
        model_order = [
            *configured_order,
            *(name for name in models if name not in selected),
        ]
        state["model_order"] = model_order
        mode = ft.Dropdown(
            label="Mode urutan",
            value=state["model_mode"],
            options=[
                ft.dropdown.Option("automatic"),
                ft.dropdown.Option("manual"),
            ],
            on_change=lambda event: (
                state.__setitem__("model_mode", event.control.value),
                render(),
            ),
        )
        checks: list[ft.Checkbox] = []
        rows: list[ft.Control] = []
        for name in model_order:
            checkbox = ft.Checkbox(
                label=name,
                value=name in selected,
                on_change=lambda event, model=name: toggle_model(
                    model, bool(event.control.value)
                ),
            )
            checks.append(checkbox)
            if mode.value == "manual" and name in selected:
                position = configured_order.index(name)
                rows.append(
                    ft.Row(
                        [
                            checkbox,
                            ft.IconButton(
                                ft.Icons.ARROW_UPWARD,
                                disabled=position == 0,
                                on_click=lambda _, model=name: move_model(model, -1),
                            ),
                            ft.IconButton(
                                ft.Icons.ARROW_DOWNWARD,
                                disabled=position == len(configured_order) - 1,
                                on_click=lambda _, model=name: move_model(model, 1),
                            ),
                        ]
                    )
                )
            else:
                rows.append(checkbox)
        return [
            mode,
            ft.Column(rows, spacing=1),
            ft.ElevatedButton(
                "Simpen urutan model",
                on_click=lambda _: page.run_task(
                    admin_action,
                    "PUT",
                    f"/api/admin/{state['uid']}/models",
                    {
                        "mode": state["model_mode"],
                        "models": [
                            name
                            for name in state["model_order"]
                            if name in state["model_selection"]
                        ],
                    },
                ),
            ),
        ]

    def toggle_model(name: str, enabled: bool) -> None:
        selected = list(state.get("model_selection", []))
        order = list(state.get("model_order", []))
        if enabled and name not in selected:
            selected.append(name)
        elif not enabled and name in selected:
            selected.remove(name)
        state["model_selection"] = selected
        state["model_order"] = [
            *selected,
            *(model for model in order if model not in selected),
        ]
        render()

    def move_model(name: str, direction: int) -> None:
        order = list(state.get("model_selection", []))
        position = order.index(name)
        target = position + direction
        if target < 0 or target >= len(order):
            return
        order[position], order[target] = order[target], order[position]
        state["model_order"] = order
        render()

    def render_admin_drive() -> list[ft.Control]:
        data = state.get("admin_data") or {}
        buttons = [
            ft.ElevatedButton(
                "LEBETKEUN KITAB",
                on_click=lambda _: page.run_task(
                    admin_action, "POST", f"/api/admin/{state['uid']}/drive/sync"
                ),
            ),
            ft.TextButton(
                "Jeda",
                on_click=lambda _: page.run_task(
                    admin_action, "POST", f"/api/admin/{state['uid']}/drive/pause"
                ),
            ),
            ft.TextButton(
                "Lanjutkeun",
                on_click=lambda _: page.run_task(
                    admin_action, "POST", f"/api/admin/{state['uid']}/drive/resume"
                ),
            ),
            ft.TextButton(
                "Segarkan",
                on_click=lambda _: page.run_task(load_admin_section),
            ),
        ]
        controls: list[ft.Control] = [
            ft.Text("Idin Drive: " + ("siap" if data.get("authorized") else "can can")),
            ft.Text(f"Folder: {data.get('folder_id', '')}"),
            ft.Row(buttons, wrap=True),
            box(ft.Text(_json_text(data), selectable=True)),
        ]
        if not data.get("authorized"):
            controls.append(
                ft.ElevatedButton(
                    "Mimitian idin Google Drive",
                    on_click=lambda _: page.run_task(start_drive_oauth),
                )
            )
        if state.get("oauth_url"):
            callback_url = ft.TextField(
                label="Tempel URL callback Google lengkep",
                multiline=True,
                min_lines=2,
                max_lines=4,
            )
            controls.extend(
                [
                    ft.TextButton("Buka otorisasi Google", url=state["oauth_url"]),
                    callback_url,
                    ft.ElevatedButton(
                        "Rengsekeun otorisasi",
                        on_click=lambda _: page.run_task(
                            finish_drive_oauth,
                            callback_url.value or "",
                        ),
                    ),
                ]
            )
        for item in data.get("files", []):
            if item.get("state") == "failed":
                controls.append(
                    ft.TextButton(
                        f"Coba deui {item.get('name', '')}",
                        on_click=lambda _, file_id=item.get("file_id", ""): page.run_task(
                            admin_action,
                            "POST",
                            f"/api/admin/{state['uid']}/drive/retry/{file_id}",
                        ),
                    )
                )
        return controls

    async def start_drive_oauth() -> None:
        try:
            response = await api(
                "POST",
                f"/api/admin/{state['uid']}/drive/oauth/start",
                admin=True,
            )
            state["oauth_state"] = response["state"]
            state["oauth_url"] = response["authorization_url"]
            state["admin_data"] = {**(state.get("admin_data") or {}), "oauth": response}
            show_notice("Buka tautan Google, teras tempel URL callback localhost ka dieu.")
        except RuntimeError as error:
            show_notice(str(error), error=True)
        render()

    def render_admin_settings_password() -> list[ft.Control]:
        password = ft.TextField(label="Sandi Pengaturan anyar", password=True, can_reveal_password=True)
        confirm = ft.TextField(label="Ulangi sandi", password=True, can_reveal_password=True)
        return [
            password,
            confirm,
            ft.ElevatedButton(
                "Simpen sandi",
                on_click=lambda _: page.run_task(
                    admin_action,
                    "PUT",
                    f"/api/admin/{state['uid']}/settings-password",
                    {"password": password.value or "", "confirmation": confirm.value or ""},
                ),
            ),
        ]

    def render_admin_controls() -> list[ft.Control]:
        data = state.get("admin_data") or {}
        maintenance = ft.Checkbox(
            label="Mode perawatan",
            value=bool(data.get("maintenance", False)),
        )
        announcement = ft.TextField(
            label="Pengumuman pikeun pangguna",
            value=str(data.get("announcement", "")),
            max_length=1000,
            multiline=True,
        )
        daily_limit = ft.TextField(
            label="Batas per poé (0 = teu diwatesan)",
            value=str(data.get("daily_question_limit", 0)),
            keyboard_type=ft.KeyboardType.NUMBER,
        )
        guest_limit = ft.TextField(
            label="Batas per sesi tamu",
            value=str(data.get("guest_daily_question_limit", 10)),
            keyboard_type=ft.KeyboardType.NUMBER,
        )
        emergency = ft.Checkbox(
            label="Buka mode tamu tanpa sandi",
            value=bool(data.get("guest_emergency_enabled", False)),
        )
        return [
            maintenance,
            announcement,
            daily_limit,
            guest_limit,
            emergency,
            ft.ElevatedButton(
                "Simpen kontrol",
                on_click=lambda _: page.run_task(
                    admin_action,
                    "PUT",
                    f"/api/admin/{state['uid']}/runtime",
                    {
                        "maintenance": bool(maintenance.value),
                        "announcement": announcement.value or "",
                        "daily_question_limit": _safe_int(daily_limit.value),
                        "guest_daily_question_limit": _safe_int(guest_limit.value, 10),
                        "guest_emergency_enabled": bool(emergency.value),
                        "guest_emergency_expires_at": (
                            datetime.now(timezone.utc) + timedelta(hours=6)
                        ).isoformat()
                        if emergency.value
                        else "",
                    },
                ),
            ),
            ft.ElevatedButton(
                "Cabut sadaya sesi admin",
                on_click=lambda _: confirm_action(
                    "Cabut sadaya sesi admin?",
                    lambda: page.run_task(
                        admin_action,
                        "POST",
                        f"/api/admin/{state['uid']}/revoke-sessions",
                    ),
                ),
            ),
            ft.ElevatedButton(
                "Pariksa pangguna tanpa nami",
                on_click=lambda _: page.run_task(preview_unnamed_users),
            ),
            ft.Column(
                [
                    ft.Text(f"Pangguna tanpa nami: {len(state.get('unnamed_users', []))}"),
                    ft.ElevatedButton(
                        "Pupus pangguna tanpa nami",
                        disabled=not state.get("unnamed_users"),
                        on_click=lambda _: confirm_action(
                            f"Pupus {len(state.get('unnamed_users', []))} pangguna tanpa nami?",
                            lambda: page.run_task(delete_unnamed_users),
                        ),
                    ),
                ],
                spacing=4,
            ),
            ft.TextButton(
                "Bersihkeun cache key/model",
                on_click=lambda _: page.run_task(
                    admin_action,
                    "POST",
                    f"/api/admin/{state['uid']}/cache/clear",
                ),
            ),
            ft.ElevatedButton(
                "Siapkeun ekspor CSV pangguna",
                on_click=lambda _: page.run_task(download_admin_csv),
            ),
            ft.ElevatedButton(
                "Simpen CSV",
                disabled=not state.get("admin_csv"),
                on_click=lambda _: save_admin_csv(),
            ),
            ft.Text(
                str(state.get("admin_csv", ""))[:1000],
                selectable=True,
            )
            if state.get("admin_csv")
            else ft.Container(),
        ]

    async def preview_unnamed_users() -> None:
        try:
            result = await api(
                "GET",
                f"/api/admin/{state['uid']}/users-without-name",
                admin=True,
            )
            state["unnamed_users"] = result.get("uids", [])
            show_notice(f"{result.get('count', 0)} pangguna tanpa nami kapendak.")
        except RuntimeError as error:
            show_notice(str(error), error=True)
        render()

    async def download_admin_csv() -> None:
        try:
            response = await api(
                "GET",
                f"/api/admin/{state['uid']}/users.csv",
                admin=True,
            )
            state["admin_csv"] = response
            show_notice("CSV siap diunduh tina teks di handap.")
        except RuntimeError as error:
            show_notice(str(error), error=True)
        render()

    def save_admin_csv() -> None:
        if not state.get("admin_csv"):
            return
        state["file_picker_mode"] = "csv-save"
        file_picker.save_file(
            file_name="jh-users.csv",
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=["csv"],
        )

    async def delete_unnamed_users() -> None:
        uids = list(state.get("unnamed_users", []))
        if not uids:
            return
        try:
            deleted = 0
            for start in range(0, len(uids), 500):
                result = await api(
                    "DELETE",
                    f"/api/admin/{state['uid']}/users-without-name",
                    admin=True,
                    payload={"confirmed_uids": uids[start : start + 500]},
                )
                deleted += int(result.get("deleted", 0))
            state["unnamed_users"] = []
            show_notice(f"{deleted} akun parantos dipupus.")
        except RuntimeError as error:
            show_notice(str(error), error=True)
        render()

    async def remove_custom_logo() -> None:
        state["custom_logo"] = ""
        await page.client_storage.remove_async("jh_asisten_custom_logo")
        show_notice("Logo standar dipulihkeun.")
        render()

    async def finish_drive_oauth(callback_url: str) -> None:
        try:
            await api(
                "POST",
                f"/api/admin/{state['uid']}/drive/oauth/callback",
                admin=True,
                payload={"callback_url": callback_url},
            )
            state["oauth_url"] = ""
            state["oauth_state"] = ""
            show_notice("Otorisasi Drive parantos réngsé.")
            await load_admin_section()
        except RuntimeError as error:
            show_notice(str(error), error=True)
            render()

    async def render_initial() -> None:
        uid = await page.client_storage.get_async(UID_STORAGE_KEY)
        if not isinstance(uid, str) or not __import__("re").fullmatch(r"[a-f0-9]{16,32}", uid):
            uid = uuid.uuid4().hex
            await page.client_storage.set_async(UID_STORAGE_KEY, uid)
        state["uid"] = uid
        api_url = (
            await page.client_storage.get_async(API_STORAGE_KEY)
            or os.getenv("JH_API_BASE_URL", "")
        )
        try:
            state["api_url"] = normalize_api_url(api_url) if api_url else ""
        except ValueError:
            state["api_url"] = ""
        state["admin_token"] = await page.client_storage.get_async(ADMIN_STORAGE_KEY) or ""
        state["guest_token"] = await page.client_storage.get_async(GUEST_STORAGE_KEY) or ""
        state["guest"] = bool(
            await page.client_storage.get_async("jh_asisten_guest_mode")
        )
        state["pending_user_name"] = (
            await page.client_storage.get_async("jh_asisten_user_name") or ""
        )
        for key in ("custom_title", "theme", "font"):
            saved = await page.client_storage.get_async(f"jh_asisten_{key}")
            if saved:
                state[key] = saved
        state["custom_logo"] = (
            await page.client_storage.get_async("jh_asisten_custom_logo") or ""
        )
        await refresh_bootstrap()

    def render() -> None:
        page.clean()
        _, _, theme_mode = THEME_COLORS.get(
            state["theme"], THEME_COLORS["Biru"]
        )
        page.theme_mode = theme_mode
        page.bgcolor = PAGE_BACKGROUNDS.get(state["theme"], "#F6F9FC")
        title = str(state["custom_title"]).strip() or "JH Asisten AI"
        brand_header = box(
            ft.Row(
                [
                    ft.Image(
                        src_base64=state["custom_logo"],
                        src="app_icon.png" if not state["custom_logo"] else None,
                        width=46,
                        height=46,
                        fit=ft.ImageFit.CONTAIN,
                    ),
                    ft.Column(
                        [
                            ft.Text(
                                title,
                                size=20,
                                weight=ft.FontWeight.BOLD,
                                color="#07564B",
                                font_family=FONT_FAMILIES.get(state["font"]),
                            ),
                            ft.Text(
                                "Naroskeun · Nalaah · Milari",
                                size=12,
                                color="#64746C",
                            ),
                        ],
                        spacing=0,
                        expand=True,
                    ),
                    ft.Container(
                        content=ft.Text("JH", color="#FFFFFF", weight=ft.FontWeight.BOLD),
                        padding=10,
                        border_radius=24,
                        bgcolor="#D3A64B",
                    ),
                ],
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=12,
            ),
            padding=14,
        )
        name_missing = not str(
            state.get("history_stats", {}).get("name", "")
        ).strip()
        if not state["guest"] and name_missing:
            top_controls: list[ft.Control] = [brand_header]
            if state.get("notice"):
                color = "#A21D1D" if state.get("notice_error") else "#1F6D3A"
                top_controls.append(ft.Text(state["notice"], color=color))
            page.add(
                ft.Column(
                    [*top_controls, *( [ft.Text(state["notice"], color="#A21D1D" if state.get("notice_error") else "#1F6D3A", weight=ft.FontWeight.BOLD)] if state.get("notice") else [] ), *render_access_gate()],
                    spacing=16,
                    expand=True,
                    scroll=ft.ScrollMode.AUTO,
                )
            )
            page.update()
            return
        top_controls: list[ft.Control] = [
            brand_header,
            ft.Row(
                [
                    nav_button("Obrolan"),
                    nav_button("Riwayat"),
                    nav_button("Profil"),
                    nav_button("Pangaturan"),
                    nav_button("Admin"),
                ],
                wrap=True,
            ),
        ]
        if state.get("notice"):
            color = "#A21D1D" if state.get("notice_error") else "#1F6D3A"
            top_controls.append(ft.Text(state["notice"], color=color))
        screen = state["screen"]
        if screen == "Obrolan":
            content = render_chat()
        elif screen == "Riwayat":
            content = render_history()
        elif screen == "Profil":
            content = render_profile()
        elif screen == "Pangaturan":
            content = render_settings()
        else:
            content = render_admin()
        page.add(
            ft.Column(
                [*top_controls, ft.Divider(), *content],
                spacing=12,
                expand=True,
                scroll=ft.ScrollMode.AUTO,
            )
        )
        page.update()

    def _safe_int(value: str | None, default: int = 0) -> int:
        try:
            return max(0, min(10_000, int(value or default)))
        except (TypeError, ValueError):
            return default

    page.run_task(render_initial)


if __name__ == "__main__":
    ft.app(target=main)
