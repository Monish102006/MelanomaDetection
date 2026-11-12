"""Connectivity regressions; no live database or credentials required."""
import asyncio

import pytest
from pymongo.errors import ServerSelectionTimeoutError

from api import db


@pytest.fixture(autouse=True)
def clean_connection(monkeypatch):
    db.reset_db()
    for name in (
        "MONGO_URI", "MONGODB_URI", "MONGO_DB_NAME",
        "MONGO_SERVER_SELECTION_TIMEOUT_MS", "MONGO_CONNECT_TIMEOUT_MS",
        "MONGO_SOCKET_TIMEOUT_MS", "MONGO_POOL_WAIT_TIMEOUT_MS", "MONGO_MAX_POOL_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)
    yield
    db.reset_db()


@pytest.mark.parametrize("variable", ["MONGO_URI", "MONGODB_URI"])
def test_both_uri_names_select_the_uri_database(monkeypatch, variable):
    monkeypatch.setenv(variable, "mongodb://localhost:27017/clinical_records")
    assert db.get_db().name == "clinical_records"


def test_legacy_uri_precedence_and_explicit_database_override(monkeypatch):
    monkeypatch.setenv("MONGO_URI", "mongodb://localhost:27017/legacy")
    monkeypatch.setenv("MONGODB_URI", "mongodb://localhost:27017/other")
    assert db.get_db().name == "legacy"
    db.reset_db()
    monkeypatch.setenv("MONGO_DB_NAME", "melanoma_db")
    assert db.get_db().name == "melanoma_db"


def test_database_fallback_without_uri_database(monkeypatch):
    monkeypatch.setenv("MONGO_URI", "mongodb://localhost:27017")
    assert db.get_db().name == "melanoma_db"


def test_client_reuse_is_confined_to_its_event_loop(monkeypatch):
    monkeypatch.setenv("MONGO_URI", "mongodb://localhost:27017")
    sync_database = db.get_db()

    async def use_database():
        database = db.get_db()
        assert database is db.get_db()
        assert db.client.get_io_loop() is asyncio.get_running_loop()
        return database

    first_database = asyncio.run(use_database())
    second_database = asyncio.run(use_database())
    assert first_database is not sync_database
    assert second_database is not first_database


def test_ping_recovers_without_locking_out_future_requests(monkeypatch):
    class RecoveringDatabase:
        attempts = 0

        async def command(self, name):
            self.attempts += 1
            if self.attempts == 1:
                raise ServerSelectionTimeoutError("Atlas connection timed out")
            return {"ok": 1}

    database = RecoveringDatabase()
    monkeypatch.setattr(db, "get_db", lambda: database)

    async def recover():
        assert await db.ping_db() is False
        assert db.is_db_unavailable()
        assert db.get_db() is database
        assert db.get_db_diagnostics()["reason"] == "connection_timeout"
        assert await db.ping_db() is True
        assert not db.is_db_unavailable()
        assert db.get_db_diagnostics()["reason"] is None

    asyncio.run(recover())


def test_empty_timeout_has_actionable_credential_free_diagnostics(caplog):
    db.mark_db_unavailable(TimeoutError())
    assert db.get_db_diagnostics()["reason"] == "connection_timeout"
    assert "27017" in db.get_db_diagnostics()["hint"]
    db.reset_db()
    caplog.clear()
    db.mark_db_unavailable(ServerSelectionTimeoutError(
        "mongodb://someone:secret-password@private-host:27017 timed out"
    ))
    assert "secret-password" not in caplog.text
    assert "private-host" not in str(db.get_db_diagnostics())


def test_failed_initialization_closes_the_partial_client(monkeypatch):
    class InvalidDatabaseClient:
        closed = False

        def get_default_database(self, default):
            raise ValueError("Invalid database name")

        def close(self):
            self.closed = True

    client = InvalidDatabaseClient()
    monkeypatch.setenv("MONGO_URI", "mongodb://localhost:27017")
    monkeypatch.setattr(db, "AsyncIOMotorClient", lambda *args, **kwargs: client)
    assert db.get_db() is None
    assert client.closed
    assert db.get_db_diagnostics()["reason"] == "configuration_error"
