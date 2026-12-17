import os
from pathlib import Path

os.environ["DATABASE_URL"] = "sqlite:///./test_dis360.db"
os.environ["SECRET_KEY"] = "test-secret-key"
os.environ["ADMIN_PASSWORD"] = "test-admin-password"

Path("test_dis360.db").unlink(missing_ok=True)

from fastapi.testclient import TestClient
from app.main import app


def test_health_and_registration():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["database"] == "ok"
        email = "student@example.com"
        response = client.post("/register", data={"email": email, "password": "reliable-password"}, follow_redirects=False)
        assert response.status_code == 303
        assert response.headers["location"] == "/dashboard"


def test_unauthorized_dashboard_redirects():
    with TestClient(app) as client:
        response = client.get("/dashboard", follow_redirects=False)
        assert response.status_code == 303


def test_authenticated_csv_chart_and_websocket():
    with TestClient(app) as client:
        response = client.post(
            "/register",
            data={"email": "chart@example.com", "password": "reliable-password"},
            follow_redirects=False,
        )
        if response.status_code == 409:
            response = client.post(
                "/login",
                data={"email": "chart@example.com", "password": "reliable-password"},
                follow_redirects=False,
            )
        assert response.status_code == 303
        csv_path = Path("examples/sample_sales.csv")
        with csv_path.open("rb") as handle:
            result = client.post(
                "/analyze",
                data={"chart_type": "pie", "x_column": "region", "y_column": "revenue"},
                files={"data_file": (csv_path.name, handle, "text/csv")},
            )
        assert result.status_code == 200
        assert "6 строк" in result.text
        assert "Интерактивный график" in result.text
        assert "Как рассчитано" in result.text
        assert "\\u0441" not in result.text
        assert "\\u003c" not in result.text
        assert "бизнес-аналитик" in result.text
        with client.websocket_connect("/ws/status") as websocket:
            assert websocket.receive_json()["stage"] == "connected"
            websocket.send_text("test")
            assert websocket.receive_json()["stage"] == "ready"


def test_unicode_and_angle_brackets_are_readable():
    from app.services import normalize_text, pretty_json

    assert normalize_text(r"\u003cадрес\u003e") == "<адрес>"
    assert normalize_text("&lt;адрес&gt;") == "<адрес>"
    dumped = pretty_json({"answer": "<адрес> по <адрес>"})
    assert "<адрес>" in dumped
    assert r"\u003c" not in dumped
    assert r"\u0441" not in dumped

    with TestClient(app) as client:
        client.post("/register", data={"email": "unicode@example.com", "password": "reliable-password"}, follow_redirects=False)
        result = client.post(
            "/analyze",
            data={"chart_type": "bar"},
            files={"data_file": ("notes.csv", "city,note\nМосква,<адрес>\n".encode("utf-8"), "text/csv")},
        )
        assert result.status_code == 200
        assert r"\u003c" not in result.text
        assert "&lt;адрес&gt;" in result.text


def test_chat_file_context_stub_chart_and_export():
    with TestClient(app) as client:
        response = client.post("/register", data={"email": "chat@example.com", "password": "reliable-password"}, follow_redirects=False)
        assert response.status_code == 303
        created = client.post("/chat/new", follow_redirects=False)
        assert created.status_code == 303
        chat_url = created.headers["location"]
        csv_path = Path("examples/sample_sales.csv")
        with csv_path.open("rb") as handle:
            uploaded = client.post(f"{chat_url}/upload", files={"data_file": (csv_path.name, handle, "text/csv")}, follow_redirects=False)
        assert uploaded.status_code == 303
        answer = client.post(f"{chat_url}/message", data={"question": "Кратко проанализируй файл"}, follow_redirects=True)
        assert answer.status_code == 200
        assert "Демо-режим" in answer.text
        assert "6 строк" in answer.text
        chart = client.post(f"{chat_url}/chart", data={"chart_type": "pie", "x_column": "region", "y_column": "revenue"}, follow_redirects=True)
        assert chart.status_code == 200
        assert "График pie" in chart.text
        report = client.post(f"{chat_url}/export", follow_redirects=True)
        assert report.status_code == 200
        assert "Отчёт Markdown" in report.text


def test_analyze_chart_parameter_error_clears_file_and_database(monkeypatch, tmp_path):
    from dataclasses import replace

    import app.main as main
    from sqlalchemy import select

    from app.database import FileRecord, SessionLocal

    monkeypatch.setattr(main.files, "cfg", replace(main.files.cfg, upload_dir=tmp_path))
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    monkeypatch.setattr(main.charts, "cfg", replace(main.charts.cfg, upload_dir=tmp_path, output_dir=output_dir))
    with TestClient(app) as client:
        registered = client.post(
            "/register",
            data={"email": "chart-error@example.com", "password": "reliable-password"},
            follow_redirects=False,
        )
        assert registered.status_code == 303
        result = client.post(
            "/analyze",
            data={"chart_type": "not-a-chart", "x_column": "region", "y_column": "revenue"},
            files={"data_file": ("chart-error.csv", b"region,revenue\nNorth,10\n", "text/csv")},
        )
    assert result.status_code == 400
    assert "Неизвестный тип графика." in result.text
    assert list(tmp_path.glob("*")) == [output_dir]
    assert list(output_dir.iterdir()) == []
    with SessionLocal() as db:
        stored = db.scalars(select(FileRecord).where(FileRecord.original_name == "chart-error.csv")).all()
    assert stored == []


def test_chart_value_error_after_write_removes_partial_output(monkeypatch, tmp_path):
    from dataclasses import replace

    from plotly.basedatatypes import BaseFigure

    from app.config import settings
    from app.services import ChartService

    source = tmp_path / "rows.csv"
    source.write_text("region,revenue\nNorth,10\n", encoding="utf-8")
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    service = ChartService(replace(settings(), upload_dir=tmp_path, output_dir=output_dir))

    def write_then_fail(self, *args, **kwargs):
        target = args[0]
        Path(target).write_text("partial", encoding="utf-8")
        raise ValueError("after write")

    monkeypatch.setattr(BaseFigure, "write_html", write_then_fail)
    try:
        service.create(source, "bar", "region", "revenue")
    except ValueError as exc:
        assert str(exc) == "after write"
    else:
        raise AssertionError("chart parameter error was not raised")
    assert list(output_dir.iterdir()) == []

    def write_then_oserror(self, *args, **kwargs):
        Path(args[0]).write_text("partial", encoding="utf-8")
        raise OSError("disk write failed")

    monkeypatch.setattr(BaseFigure, "write_html", write_then_oserror)
    try:
        service.create(source, "bar", "region", "revenue")
    except OSError as exc:
        assert str(exc) == "disk write failed"
    else:
        raise AssertionError("chart write error was not raised")
    assert list(output_dir.iterdir()) == []


def test_analyze_write_error_keeps_disk_and_database_empty(monkeypatch, tmp_path):
    from dataclasses import replace

    import app.main as main
    from plotly.basedatatypes import BaseFigure
    from sqlalchemy import select

    from app.database import FileRecord, SessionLocal

    monkeypatch.setattr(main.files, "cfg", replace(main.files.cfg, upload_dir=tmp_path))
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    monkeypatch.setattr(main.charts, "cfg", replace(main.charts.cfg, upload_dir=tmp_path, output_dir=output_dir))
    monkeypatch.setattr(main, "cfg", replace(main.cfg, upload_dir=tmp_path, output_dir=output_dir))

    def write_then_oserror(self, *args, **kwargs):
        Path(args[0]).write_text("partial", encoding="utf-8")
        raise OSError("disk write failed")

    monkeypatch.setattr(BaseFigure, "write_html", write_then_oserror)
    with TestClient(app) as client:
        registered = client.post(
            "/register",
            data={"email": "chart-write@example.com", "password": "reliable-password"},
            follow_redirects=False,
        )
        assert registered.status_code == 303
        try:
            result = client.post(
                "/analyze",
                data={"chart_type": "bar", "x_column": "region", "y_column": "revenue"},
                files={"data_file": ("chart-write.csv", b"region,revenue\nNorth,10\n", "text/csv")},
            )
        except OSError:
            result = None
    assert result is None or result.status_code >= 500
    assert list(tmp_path.glob("*.csv")) == []
    assert list(output_dir.iterdir()) == []
    with SessionLocal() as db:
        stored = db.scalars(select(FileRecord).where(FileRecord.original_name == "chart-write.csv")).all()
    assert stored == []


def teardown_module():
    try:
        Path("test_dis360.db").unlink(missing_ok=True)
    except PermissionError:
        pass


def test_invalid_chat_upload_is_removed(monkeypatch, tmp_path):
    import app.main as main
    from app.services import FileReadError

    def reject(*args):
        raise FileReadError("Invalid input")

    monkeypatch.setattr(main.files, "analyze", reject)
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    from dataclasses import replace
    monkeypatch.setattr(main.files, "cfg", replace(main.files.cfg, upload_dir=tmp_path))
    with TestClient(app) as client:
        client.post("/register", data={"email": "cleanup@example.com", "password": "reliable-password"})
        chat = client.post("/chat/new", follow_redirects=False).headers["location"]
        result = client.post(chat + "/upload", files={"data_file": ("bad.csv", b"x", "text/csv")})
        assert result.status_code == 400
        assert list(tmp_path.iterdir()) == []
