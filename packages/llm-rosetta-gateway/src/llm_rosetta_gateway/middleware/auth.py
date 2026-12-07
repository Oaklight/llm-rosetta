"""Gateway API key authentication — before-request hook.

Validates incoming requests against the gateway's API keys stored in
SQLite (hash-based).

Key extraction uses the format native to each API standard:

- OpenAI Chat/Responses: ``Authorization: Bearer <key>``
- Anthropic: ``x-api-key: <key>``
- Google GenAI: ``x-goog-api-key: <key>`` or ``?key=<key>`` query param

When no keys are configured, behavior depends on ``open_on_no_keys``:
- ``True``:  all requests pass through.
- ``False``: requests are rejected with 403 (secure default).
"""

from __future__ import annotations

import contextvars
import dataclasses
import hashlib
import hmac
import secrets
import time
from collections import OrderedDict
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response

from ..error_codes.envelopes import detect_api_format, format_error_response
from ..keystore import INTERNAL_LABEL, INTERNAL_USAGE_BUCKET, KeyContext, KeyStore
from .request_context import is_admin_path as _is_admin_path, request_context_var

ADMIN_COOKIE_NAME = "rosetta_admin_session"

# Session lifetimes when the config says nothing.  A session idles out after
# 30 minutes; "stay signed in" keeps it for 30 days.
DEFAULT_SESSION_IDLE_MINUTES = 30
DEFAULT_SESSION_REMEMBER_DAYS = 30

#: The variant a session gets when no split is configured, or when the
#: deterministic draw falls outside every configured bucket.  Also the
#: variant every request outside a session uses (the login screen, or a
#: test double with no auth wiring): the bucket is a property of a session,
#: assigned once at login, and nothing before that point has one.
DEFAULT_VARIANT = "stable"

# Per-request auth context — set by auth hook, read by telemetry.
api_key_context_var: contextvars.ContextVar[KeyContext | None] = contextvars.ContextVar(
    "api_key_context", default=None
)

# Paths that never require authentication
_PUBLIC_PATHS = frozenset(
    {
        "/health",
        "/health/live",
        "/health/ready",
        "/favicon.ico",
        "/.well-known/change-password",
    }
)

# Key extraction strategies per API format.  The format is detected by the
# request-context middleware and stored in ``request_context_var``.  Auth
# uses it to decide *how* to extract the API key from the request.
_FORMAT_KEY_STRATEGY: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "google",
}


def _extract_key(request: Any) -> str | None:
    """Extract API key from the request using the appropriate strategy."""
    rctx = request_context_var.get()
    strategy = (
        _FORMAT_KEY_STRATEGY.get(rctx.api_format or "", "openai") if rctx else "openai"
    )

    # Always extract Bearer token as a fallback — gateway clients may
    # use a single Authorization header regardless of API format.
    auth = request.headers.get("authorization", "")
    bearer_key = auth[7:] if auth.startswith("Bearer ") else None

    if strategy == "anthropic":
        return request.headers.get("x-api-key") or bearer_key
    elif strategy == "google":
        google_key = request.headers.get("x-goog-api-key")
        if google_key:
            return google_key
        vals = request.query_params.get("key")
        if vals:
            return vals[0]
        return bearer_key
    else:
        return bearer_key


def _error_for_path(path: str, status: int, message: str) -> Response:
    """Return an error response in the format matching the API standard.

    Non-admin responses include CORS headers because before_request
    short-circuits bypass after_request where they would normally be set.
    """
    api_format = detect_api_format(path)

    # Auth errors use format-specific error types that match each
    # provider SDK's expectations.
    if api_format == "anthropic":
        error_type = "authentication_error"
    else:
        error_type = "invalid_request_error"

    return format_error_response(
        api_format,
        status,
        message,
        error_type=error_type,
        error_code="invalid_api_key" if api_format == "openai" else None,
        google_status="UNAUTHENTICATED"
        if api_format == "google"
        else "INVALID_ARGUMENT",
        cors=not _is_admin_path(path),
    )


def check_admin_auth(request: Any, auth_state: AuthState) -> Response | None:
    """Authenticate admin panel requests.

    Returns ``None`` to allow the request, or a 401 response to block it.
    Unauthenticated HTML page requests are allowed through so the JS
    login UI can render.
    """
    if not auth_state.admin_password:
        return None  # no password configured → pass through

    path = request.path

    # Login, logout, and auth-check endpoints are always accessible
    if path in ("/admin/api/login", "/admin/api/logout", "/admin/api/auth-check"):
        return None

    # Check X-Admin-Token header — accepts the internal_token directly
    # so users can curl admin endpoints with the token copied from settings.
    header_token = request.headers.get("x-admin-token", "")
    if (
        header_token
        and auth_state.internal_token
        and hmac.compare_digest(header_token, auth_state.internal_token)
    ):
        return None

    # Check session cookie (browser sessions)
    cookie_token = request.cookies.get(ADMIN_COOKIE_NAME, "")
    if cookie_token and auth_state.validate_session(cookie_token):
        return None

    # Block unauthenticated API calls
    if path.startswith("/admin/api/"):
        return JSONResponse({"error": "Admin authentication required"}, status_code=401)

    # HTML page requests pass through — JS handles login UI
    return None


@dataclasses.dataclass(slots=True)
class SessionInfo:
    """Metadata for an active admin session."""

    created_at: float
    ip: str
    last_seen: float = 0.0
    #: Whether the session outlives the browser.  A remembered session gets a
    #: persistent cookie; the flag is kept so a password change can mint the
    #: replacement session with the same lifetime the user asked for.
    remember: bool = False
    #: Which same-origin frontend build this session was bucketed into,
    #: decided once at login (`AuthState.create_session`) and never
    #: reconsidered.  A UI choice only: no `/admin/api/*` authorization
    #: decision reads it, and nothing client-supplied can set or change it
    #: for a real session — see `_draw_variant`.
    variant: str = DEFAULT_VARIANT


def _draw_variant(session_id: str, split: dict[str, float]) -> str:
    """Deterministically bucket *session_id* against a configured *split*.

    *split* maps a variant name to the fraction of new sessions it should
    get (e.g. ``{"b": 0.1}`` is 10%); the remainder — including an empty or
    absent split — gets `DEFAULT_VARIANT`.  Hashing `session_id` itself
    (`secrets.token_hex(32)`, unknown to the client until the login
    response sets it) needs no extra RNG state and keeps the draw tied to a
    value nothing client-supplied can choose, so repeated logins cannot be
    used to re-roll a bucket.

    Variant names are sorted before the fractions are accumulated, so the
    draw does not depend on a config dict's own iteration order.
    """
    if not split:
        return DEFAULT_VARIANT
    digest = hashlib.sha256(session_id.encode("ascii")).digest()
    draw = int.from_bytes(digest[:8], "big") / 2**64
    cumulative = 0.0
    for name in sorted(split):
        cumulative += split[name]
        if draw < cumulative:
            return name
    return DEFAULT_VARIANT


class LoginLimiter:
    """Per-client failure counter for the admin password endpoints.

    A client is locked for ``lockout_seconds`` after ``max_attempts`` failures.
    The table holds at most ``max_entries`` clients: when it is full, the
    oldest client that is not locked goes first, so a flood of one-off
    addresses cannot evict a client that is locked out.
    """

    def __init__(
        self,
        *,
        max_attempts: int = 5,
        lockout_seconds: float = 300.0,
        max_entries: int = 4096,
    ) -> None:
        self.max_attempts = max_attempts
        self.lockout_seconds = lockout_seconds
        self.max_entries = max_entries
        # client -> [failure count, locked_until (monotonic; 0.0 = not locked)]
        self._records: OrderedDict[str, list[float]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._records)

    @staticmethod
    def client_of() -> str:
        """The client the current request is counted under.

        It is the address the request context resolved under the trusted-proxy
        policy; nothing here reads a forwarding header.
        """
        ctx = request_context_var.get()
        return ctx.client_ip if ctx else "unknown"

    def check(self, client: str) -> tuple[bool, float]:
        """Return ``(is_blocked, retry_after_seconds)`` for *client*."""
        rec = self._records.get(client)
        if not rec:
            return False, 0.0
        now = time.monotonic()
        if rec[1] and now < rec[1]:
            return True, rec[1] - now
        return False, 0.0

    def record_failure(self, client: str) -> None:
        """Count a failure; lock *client* out after ``max_attempts``."""
        now = time.monotonic()
        rec = self._records.get(client)
        if rec is None:
            rec = self._records[client] = [0, 0.0]
            self._evict(now)
        elif rec[1] and now >= rec[1]:
            # A previous lockout has expired: start counting again.
            rec[0], rec[1] = 0, 0.0
        self._records.move_to_end(client)
        rec[0] += 1
        if rec[0] >= self.max_attempts:
            rec[1] = now + self.lockout_seconds

    def clear(self, client: str) -> None:
        """Forget *client* after a successful login."""
        self._records.pop(client, None)

    def _evict(self, now: float) -> None:
        while len(self._records) > self.max_entries:
            victim = next(
                (c for c, r in self._records.items() if not (r[1] and now < r[1])),
                None,
            )
            self._records.pop(
                victim if victim is not None else next(iter(self._records))
            )


def request_is_https(request: Any) -> bool:
    """Whether the current request arrived over HTTPS (see ``ProxyPolicy.is_https``)."""
    ctx = request_context_var.get()
    return bool(ctx and ctx.https)


class AuthState:
    """Mutable state container for auth hook — allows hot-reload from admin."""

    def __init__(
        self,
        keystore: KeyStore | None,
        internal_token: str | None,
        admin_password: str | None = None,
        open_on_no_keys: bool = False,
        session_idle_minutes: int = DEFAULT_SESSION_IDLE_MINUTES,
        session_remember_days: int = DEFAULT_SESSION_REMEMBER_DAYS,
        ab_variant: dict[str, float] | None = None,
    ) -> None:
        self.keystore = keystore
        self.internal_token = internal_token
        self.admin_password = admin_password
        self.open_on_no_keys = open_on_no_keys
        self.session_idle_minutes = session_idle_minutes
        self.session_remember_days = session_remember_days
        self.ab_variant = dict(ab_variant or {})
        self._sessions: dict[str, SessionInfo] = {}
        self.login_limiter = LoginLimiter()

    def _has_keys(self) -> bool:
        return self.keystore.has_keys() if self.keystore else False

    # ── Session management ──

    def configure_sessions(
        self, idle_minutes: int | None = None, remember_days: int | None = None
    ) -> None:
        """Apply the configured session lifetimes.

        A shorter idle window takes effect on the next request: a session that
        is already older than the new window is refused, not grandfathered in.
        """
        if idle_minutes is not None:
            self.session_idle_minutes = max(0, int(idle_minutes))
        if remember_days is not None:
            self.session_remember_days = max(0, int(remember_days))

    def configure_ab_variant(self, split: dict[str, float] | None) -> None:
        """Apply the configured A/B split.

        Only new sessions are affected: an existing session keeps the
        variant it drew at login, so changing the split mid-flight cannot
        move anyone already bucketed from under them.
        """
        self.ab_variant = dict(split or {})

    @property
    def idle_seconds(self) -> float:
        """Idle window in seconds; 0 means a session never idles out."""
        return self.session_idle_minutes * 60.0

    @property
    def remember_seconds(self) -> int:
        """Persistent-cookie lifetime in seconds; 0 means "not offered"."""
        return self.session_remember_days * 86400

    def create_session(self, ip: str = "", remember: bool = False) -> str:
        """Create a new admin session and return the session ID.

        The frontend variant is drawn here, once, from the configured split
        — never read back from anything the client sends on later requests.
        """
        session_id = secrets.token_hex(32)
        now = time.time()
        self._sessions[session_id] = SessionInfo(
            created_at=now,
            ip=ip,
            last_seen=now,
            remember=remember and self.remember_seconds > 0,
            variant=_draw_variant(session_id, self.ab_variant),
        )
        return session_id

    def get_session(self, session_id: str) -> SessionInfo | None:
        """Return a session's metadata without touching its idle clock."""
        return self._sessions.get(session_id)

    def validate_session(self, session_id: str) -> bool:
        """Check whether a session ID is valid, and slide its idle clock.

        A remembered session and an idle window describe different promises, so
        only one of them applies to a given session.  "Stay signed in" means
        "until you sign out, or until the cookie's own lifetime ends" — the
        idle window would otherwise cut it short after a coffee break.  A
        session without the box is the opposite: it ends after a period of not
        being used.

        Expiry is decided when the session is used rather than on a timer, so
        no background task can be starved by a restart.
        """
        info = self._sessions.get(session_id)
        if info is None:
            return False
        now = time.time()
        if info.remember:
            lifetime = self.remember_seconds
            if lifetime and now - info.created_at > lifetime:
                del self._sessions[session_id]
                return False
            info.last_seen = now
            return True
        idle = self.idle_seconds
        if idle and now - (info.last_seen or info.created_at) > idle:
            del self._sessions[session_id]
            return False
        info.last_seen = now
        return True

    def invalidate_session(self, session_id: str) -> bool:
        """Remove a single session. Returns True if it existed."""
        return self._sessions.pop(session_id, None) is not None

    def invalidate_all_sessions(self) -> int:
        """Remove all sessions. Returns the count of cleared sessions."""
        count = len(self._sessions)
        self._sessions.clear()
        return count

    @property
    def session_count(self) -> int:
        return len(self._sessions)

    # ── Token rotation ──

    def rotate_internal_token(self) -> str:
        """Generate a new internal token.

        Sessions are NOT invalidated — they are decoupled from the token.

        Returns:
            The new internal_token.
        """
        self.internal_token = f"rsk-internal-{secrets.token_hex(16)}"
        return self.internal_token

    def change_password(self, new_password: str) -> None:
        """Update the admin password and invalidate all sessions."""
        self.admin_password = new_password
        self.invalidate_all_sessions()


def create_auth_hook(auth_state: AuthState) -> Any:
    """Return a before-request hook that validates API keys.

    The hook reads from ``auth_state`` which can be mutated by the admin
    panel's hot-reload logic.
    """

    async def auth_hook(request: Any) -> Response | None:
        # Reset per-request context before any early return so downstream
        # hooks never see a stale value from a previous request.
        api_key_context_var.set(None)

        # CORS preflight must bypass auth — browsers send no credentials
        # on OPTIONS and need CORS headers back to proceed with the
        # actual request.
        if (
            request.method == "OPTIONS"
            and request.headers.get("origin")
            and request.headers.get("access-control-request-method")
        ):
            return None

        path = request.path

        # Public paths skip auth
        if path in _PUBLIC_PATHS:
            return None

        # Admin panel auth is a separate concern from API key auth
        if path.startswith("/admin"):
            return check_admin_auth(request, auth_state)

        # API paths: extract key using format-appropriate strategy
        key = _extract_key(request)

        # Check internal token first (admin panel test requests) —
        # must run before the "no keys" gate so admin tests work on
        # fresh instances that haven't configured client API keys yet.
        if key and auth_state.internal_token and key == auth_state.internal_token:
            api_key_context_var.set(
                KeyContext(
                    label=INTERNAL_LABEL,
                    key_hash=hashlib.sha256(key.encode()).hexdigest(),
                    usage_bucket=INTERNAL_USAGE_BUCKET,
                    internal=True,
                )
            )
            return None

        if not auth_state._has_keys():
            if auth_state.open_on_no_keys:
                return None
            return _error_for_path(
                path, 403, "No API keys configured. Generate one in the admin panel."
            )

        if not key:
            return _error_for_path(path, 401, "Invalid or missing API key")

        ctx: KeyContext | None = None
        if auth_state.keystore:
            result = auth_state.keystore.validate(key)
            if result is not None:
                key_id, ctx = result
                auth_state.keystore.touch(key_id)
        if ctx is None:
            return _error_for_path(path, 401, "Invalid or missing API key")

        api_key_context_var.set(
            dataclasses.replace(ctx, key_hash=hashlib.sha256(key.encode()).hexdigest())
        )
        return None

    return auth_hook
