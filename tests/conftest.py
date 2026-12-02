import os
import shutil
import sys
import tempfile

import psycopg
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="session")
def database_url():
    """DATABASE_URL if set (CI); else an embedded pgserver; else skip DB tests."""
    url = os.environ.get("DATABASE_URL")
    if url:
        yield url
        return
    try:
        import pgserver
    except ImportError:
        pytest.skip("no DATABASE_URL and pgserver not installed")
    tmp = tempfile.mkdtemp(prefix="pgtest-")
    server = pgserver.get_server(tmp, cleanup_mode="stop")
    try:
        yield server.get_uri()
    finally:
        server.cleanup()
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="session")
def client(database_url):
    os.environ["DATABASE_URL"] = database_url
    from fastapi.testclient import TestClient

    from src.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def client_nodb(monkeypatch):
    """App with no DATABASE_URL: model loads, pool is None. Needs no Postgres."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from fastapi.testclient import TestClient

    from src.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def clean_tables(request):
    """Empty decisions/feedback before each test that uses the DB."""
    if "client" not in request.fixturenames:
        yield
        return
    url = request.getfixturevalue("database_url")
    request.getfixturevalue("client")
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("TRUNCATE feedback, decisions")
    yield
