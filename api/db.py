"""
MongoDB database connection and utility functions.
"""
import asyncio
import logging
import os
from urllib.parse import parse_qs

from motor.motor_asyncio import AsyncIOMotorClient

logger = logging.getLogger(__name__)

# Global client instance
client = None
db = None
_client_loop = None

# Diagnostic connection-state tracking (never locks out requests).
_connection_failed = False
_last_error = None
_last_error_type = None


def _positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def get_db_diagnostics() -> dict:
    """Describe the last connectivity check without exposing credentials or hosts."""
    error = (_last_error or "").lower()
    if not _connection_failed:
        return {"error_type": None, "reason": None, "hint": None}
    if "certificate" in error or "ssl" in error or "tls" in error:
        reason = "tls_error"
        hint = "Check the CA certificates and TLS interception by a VPN or proxy."
    elif any(word in error for word in ("dns", "nxdomain", "name resolution")):
        reason = "dns_error"
        hint = "Check DNS resolution of the Atlas SRV hostname."
    elif "authentication failed" in error or "bad auth" in error:
        reason = "authentication_error"
        hint = "Check the Atlas database user credentials and URI password encoding."
    elif _last_error_type == "TimeoutError" or "timed out" in error or "timeout" in error:
        reason = "connection_timeout"
        hint = (
            "Check Atlas Network Access for the API host's public IP, and outbound "
            "TCP port 27017. Run the API outside a network-restricted sandbox."
        )
    else:
        reason = "configuration_error" if client is None else "connection_error"
        hint = "Check MONGO_URI or MONGODB_URI and the database client configuration."
    return {"error_type": _last_error_type, "reason": reason, "hint": hint}


def _is_cancelled_error(exc: BaseException | None) -> bool:
    """Return True for transient operation/task cancellation errors."""
    if exc is None:
        return False
    if isinstance(exc, asyncio.CancelledError):
        return True
    return "operation cancelled" in str(exc).lower()


def is_db_unavailable() -> bool:
    """Return True if the last MongoDB check recorded a connection failure."""
    return _connection_failed


def mark_db_unavailable(
    exc: BaseException | None = None,
    cooldown_seconds: float = 0.0,
) -> None:
    """Record a MongoDB failure for diagnostics without blocking future requests."""
    global _connection_failed, _last_error, _last_error_type
    if _is_cancelled_error(exc):
        return
    if exc is not None:
        _last_error = str(exc) or type(exc).__name__
        _last_error_type = type(exc).__name__
    previous_failure = _connection_failed
    _connection_failed = True
    if not previous_failure:
        details = get_db_diagnostics()
        logger.warning("MongoDB connection error (%s): %s", details["reason"], details["hint"])


def mark_db_available() -> None:
    """Clear the diagnostic failure state after a successful database operation."""
    global _connection_failed, _last_error, _last_error_type
    was_down = _connection_failed
    _connection_failed = False
    _last_error = None
    _last_error_type = None
    if was_down:
        logger.info("MongoDB connectivity restored.")


def get_db():
    """Get the MongoDB database instance.

    Returns None only when the URI is unset or client initialization fails.
    Always returns the database handle so every request attempts MongoDB
    directly rather than being blocked by a cooldown timer.
    """
    global client, db, _client_loop

    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None

    if db is not None:
        if (
            running_loop is not None
            and _client_loop is not running_loop
        ):
            close_db()
        else:
            return db

    mongo_uri = (os.getenv("MONGO_URI") or os.getenv("MONGODB_URI") or "").strip()
    if not mongo_uri:
        mark_db_unavailable(ValueError("MONGO_URI or MONGODB_URI is required"))
        return None

    new_client = None
    try:
        client_kwargs = {
            "serverSelectionTimeoutMS": _positive_int("MONGO_SERVER_SELECTION_TIMEOUT_MS", 10000),
            "connectTimeoutMS": _positive_int("MONGO_CONNECT_TIMEOUT_MS", 10000),
            "socketTimeoutMS": _positive_int("MONGO_SOCKET_TIMEOUT_MS", 20000),
            "waitQueueTimeoutMS": _positive_int("MONGO_POOL_WAIT_TIMEOUT_MS", 10000),
            "maxPoolSize": _positive_int("MONGO_MAX_POOL_SIZE", 100),
            "heartbeatFrequencyMS": 10000,
            "maxIdleTimeMS": 60000,
            "retryWrites": True,
            "retryReads": True,
        }
        if running_loop is not None:
            client_kwargs["io_loop"] = running_loop
        options = {
            key.lower(): values[-1].lower()
            for key, values in parse_qs(mongo_uri.partition("?")[2]).items()
        }
        tls_option = options.get("tls", options.get("ssl"))
        uses_tls = tls_option == "true" or (
            mongo_uri.lower().startswith("mongodb+srv://") and tls_option != "false"
        )
        if uses_tls and "tlscafile" not in options:
            import certifi
            client_kwargs["tlsCAFile"] = certifi.where()

        new_client = AsyncIOMotorClient(mongo_uri, **client_kwargs)
        database_name = os.getenv("MONGO_DB_NAME", "").strip()
        database = (
            new_client.get_database(database_name)
            if database_name
            else new_client.get_default_database(default="melanoma_db")
        )
        client = new_client
        db = database
        _client_loop = running_loop
        # Constructing a lazy Motor client does not prove connectivity.
        logger.info("MongoDB client initialised (connection will be verified on first use).")
    except Exception as e:
        if new_client is not None:
            new_client.close()
        client = None
        db = None
        _client_loop = None
        mark_db_unavailable(e)

    return db


def close_db() -> None:
    """Close the MongoDB client cleanly during shutdown or reset."""
    global client, db, _client_loop
    if client is not None:
        try:
            client.close()
        except Exception:
            pass
    client = None
    db = None
    _client_loop = None


def reset_db() -> None:
    """Force a fresh connection attempt on the next get_db() call."""
    global _connection_failed, _last_error, _last_error_type
    close_db()
    _connection_failed = False
    _last_error = None
    _last_error_type = None
    logger.info("MongoDB client reset — will reconnect on next request.")


async def ping_db(timeout_seconds: float = 10.0, force: bool = False) -> bool:
    """Check connectivity, optionally recreating a previously failed client."""
    if force and _connection_failed:
        reset_db()
    database = get_db()
    if database is None:
        return False
    try:
        await asyncio.wait_for(database.command("ping"), timeout=timeout_seconds)
        mark_db_available()
        return True
    except Exception as exc:
        mark_db_unavailable(exc)
        return False
