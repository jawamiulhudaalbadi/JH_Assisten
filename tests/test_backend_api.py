from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

import backend_api


def test_startup_loads_existing_index_once_and_guest_bootstrap_is_guest(monkeypatch):
    class Manager:
        def snapshot(self):
            return {"generation": 0}

    load_index = Mock(return_value=object())
    original_isfile = backend_api.os.path.isfile
    monkeypatch.setattr(backend_api, "_read_runtime_secrets", lambda: {})
    monkeypatch.setattr(backend_api, "credentials_json_from_secrets", lambda _: {})
    monkeypatch.setattr(backend_api, "get_firestore_client", lambda _: None)
    monkeypatch.setattr(backend_api, "DriveSyncManager", Manager)
    monkeypatch.setattr(
        backend_api.os.path,
        "isfile",
        lambda path: path.endswith("faiss_index/index.faiss")
        or original_isfile(path),
    )
    monkeypatch.setattr(
        backend_api,
        "_key_records_for_startup",
        lambda *_: [SimpleNamespace(key="index-key")],
    )
    monkeypatch.setattr(backend_api, "load_search_index", load_index)
    monkeypatch.setattr(backend_api, "get_admin_session_epoch", lambda _: 0)
    monkeypatch.setattr(backend_api, "get_runtime_config", lambda _: {})
    monkeypatch.setattr(backend_api, "firestore_status", lambda: "unavailable")

    with TestClient(backend_api.app) as client:
        health = client.get("/api/health")
        guest = client.get(
            "/api/user/aaaaaaaaaaaaaaaa/bootstrap?guest=true",
            headers={"X-Device-Uid": "aaaaaaaaaaaaaaaa"},
        )

    assert health.status_code == 200
    assert health.json()["index_loaded"] is True
    assert guest.status_code == 200
    assert guest.json()["guest"] is True
    assert guest.json()["messages"] == []
    assert guest.json()["saved_chats"] == []
    assert backend_api.app.state.index is not None
    load_index.assert_called_once_with("index-key")


def test_admin_csv_exports_every_user_page(monkeypatch):
    class Manager:
        def snapshot(self):
            return {"generation": 0}

    original_isfile = backend_api.os.path.isfile
    pages = [
        {
            "items": [{"uid": f"{index:016x}", "name": f"User {index}"} for index in range(25)],
            "next_cursor": ("", "0000000000000018"),
        },
        {"items": [{"uid": "0000000000000019", "name": "User 25"}], "next_cursor": None},
    ]
    read_page = Mock(side_effect=pages)
    write_csv = Mock(return_value="uid,name\n")
    monkeypatch.setattr(backend_api, "_read_runtime_secrets", lambda: {})
    monkeypatch.setattr(backend_api, "credentials_json_from_secrets", lambda _: {})
    monkeypatch.setattr(backend_api, "get_firestore_client", lambda _: None)
    monkeypatch.setattr(backend_api, "DriveSyncManager", Manager)
    monkeypatch.setattr(
        backend_api.os.path,
        "isfile",
        lambda path: False if path.endswith("faiss_index/index.faiss") else original_isfile(path),
    )
    monkeypatch.setattr(backend_api, "get_admin_session_epoch", lambda _: 0)
    monkeypatch.setattr(backend_api, "verify_admin_session_token", lambda *_: True)
    monkeypatch.setattr(backend_api, "get_admin_user_page", read_page)
    monkeypatch.setattr(backend_api, "export_admin_users_csv", write_csv)

    with TestClient(backend_api.app) as client:
        response = client.get(
            "/api/admin/aaaaaaaaaaaaaaaa/users.csv",
            headers={
                "X-Device-Uid": "aaaaaaaaaaaaaaaa",
                "Authorization": "Bearer test-token",
            },
        )

    assert response.status_code == 200
    assert response.text == "uid,name\n"
    assert read_page.call_count == 2
    exported_users = write_csv.call_args.args[0]
    assert len(exported_users) == 26


def test_guest_audio_transcription_failure_is_saved_as_chat_answer(monkeypatch):
    class Manager:
        def snapshot(self):
            return {"generation": 0, "result": None}

        def is_index_busy(self):
            return False

    original_isfile = backend_api.os.path.isfile
    monkeypatch.setattr(backend_api, "_read_runtime_secrets", lambda: {})
    monkeypatch.setattr(backend_api, "credentials_json_from_secrets", lambda _: {})
    monkeypatch.setattr(backend_api, "get_firestore_client", lambda _: None)
    monkeypatch.setattr(backend_api, "DriveSyncManager", Manager)
    monkeypatch.setattr(
        backend_api.os.path,
        "isfile",
        lambda path: False if path.endswith("faiss_index/index.faiss") else original_isfile(path),
    )
    monkeypatch.setattr(backend_api, "get_admin_session_epoch", lambda _: 0)
    monkeypatch.setattr(backend_api, "get_runtime_config", lambda _: {"guest_daily_question_limit": 10})
    monkeypatch.setattr(backend_api, "_build_chat_keys", lambda *_: ["test-key"])
    monkeypatch.setattr(backend_api, "transcribe_audio", Mock(side_effect=ValueError("transcription unavailable")))
    enqueue_question = Mock()
    monkeypatch.setattr(backend_api, "enqueue_guest_question", enqueue_question)
    uid = "bbbbbbbbbbbbbbbb"
    guest_token = backend_api._new_guest_ticket(uid)

    with TestClient(backend_api.app) as client:
        response = client.post(
            f"/api/user/{uid}/guest-chat",
            headers={"X-Device-Uid": uid, "X-Guest-Token": guest_token},
            json={
                "question": "",
                "chat_id": "c" * 12,
                "media": [
                    {
                        "type": "audio",
                        "source_type": "base64",
                        "mime_type": "audio/wav",
                        "data": "YXVkaW8=",
                    }
                ],
            },
        )

    assert response.status_code == 200
    messages = response.json()["messages"]
    assert messages[0]["content"] == "Pesan suanten tanapi gambar terlampir."
    assert messages[1]["content"].startswith(
        "Pesan tidak dapat diproses: transcription unavailable"
    )
    assert response.json()["error"]
    enqueue_question.assert_called_once_with(None)
