"""Provider runtime configuration — connection info, auth, and key rotation.

This module contains the data classes that describe *how* to talk to an
upstream provider at the transport level:

* :class:`KeyRing` — round-robin API key selector.
* :class:`ProviderInfo` — base URL, auth headers, URL templates.
* Auth header builder functions (``openai_auth``, ``anthropic_auth``,
  ``google_auth``), thin wrappers over the one credential-scheme table in
  :mod:`transport.credential_schemes`.

Higher-level factory logic (shim resolution, config parsing) stays in
``gateway.config.providers``.
"""

from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any

from .credential_schemes import auth_headers, credential_fingerprint
from .token_refresh import RefreshState
from .lane_allowance import UNBOUND, LaneAllowanceSink

# Type alias for auth-header builder callables
AuthHeaderFn = Callable[[str], dict[str, str]]

# Sentinel API key used when token_command will be resolved asynchronously
# after the event loop starts.  Deliberately not a plausible key format so
# upstream providers reject it immediately if it leaks past the readiness
# guard.
TOKEN_PENDING_SENTINEL = "__token_pending__"

# The credential a request actually went out with.  ``auth_headers()`` is
# synchronous and is called once per upstream request from the task that will
# also see the response, so a context variable carries the key from the header
# build to the in-band quota handler without leaking across concurrent
# requests.  ``None`` for a keyless request.
_ACTIVE_CREDENTIAL: ContextVar[str | None] = ContextVar(
    "rosetta_active_credential", default=None
)

# Characters used by OpenCode's identifier encoding (base62).
_BASE62 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Per-upstream-request identifier sequence.  Process-scoped so the minted id
# differs between requests even though ProviderInfo copies are per request.
_REQUEST_SEQ = itertools.count(1)


# ---------------------------------------------------------------------------
# API key rotation (round-robin)
# ---------------------------------------------------------------------------


class NoUntriedCredential(Exception):
    """The last eligible alternative disappeared before the retry was sent."""


def clear_active_credential() -> None:
    """A transport that does not select a key must not inherit a previous send's key."""
    _ACTIVE_CREDENTIAL.set(None)


class KeyRing:
    """Round-robin API key selector.

    Accepts a single key string **or** a comma-separated list of keys.
    Each call to :meth:`next` returns the next key in rotation.
    """

    def __init__(
        self,
        keys_csv: str,
        *,
        usable: Callable[[str], bool] | None = None,
    ) -> None:
        self._keys = [k.strip() for k in keys_csv.split(",") if k.strip()]
        self.refresh_state = RefreshState()
        self._idx = 0
        self._usable = usable

    def set_usable(self, usable: Callable[[str], bool] | None) -> None:
        """Install (or clear) the predicate that says a key may be used.

        The predicate is consulted on every selection, so quota demotions
        take effect without rebuilding the ring.
        """
        self._usable = usable

    def add_usable(self, usable: Callable[[str], bool]) -> None:
        """AND *usable* into the predicate the ring already consults.

        One ring can be shared by several provider entries — a group's
        channels and its typed face — and each binds its own quota/429 view.
        A later bind must not replace an earlier one, or the channel that
        happened to bind last would decide which credential records the whole
        account honours.
        """
        previous = self._usable
        if previous is None:
            self._usable = usable
        else:
            self._usable = lambda key: previous(key) and usable(key)

    def keys(self) -> tuple[str, ...]:
        """Return the configured keys in order (never logged or returned)."""
        return tuple(self._keys)

    def _is_usable(self, key: str, refused: frozenset[str]) -> bool:
        return (not refused or credential_fingerprint(key) not in refused) and (
            self._usable is None or self._usable(key)
        )

    def any_usable(self, refused: frozenset[str] = frozenset()) -> bool:
        """Whether at least one key may be used right now.

        The provider-level half of eligibility: a ring whose every key is
        demoted or disabled cannot serve this request, so the provider is not
        a candidate — as opposed to :meth:`next`, which falls back to the
        whole ring because a provider that *was* chosen must still send
        something.
        """
        return any(self._is_usable(key, refused) for key in self._keys)

    def refresh(self, keys_csv: str) -> int | None:
        """Replace all keys atomically via reference swap.

        No lock needed: both ``next()`` and ``refresh()`` run on the
        same asyncio event-loop thread.  CPython's GIL guarantees that
        the list reference assignment (``self._keys = new``) is atomic
        for concurrent readers.  A ``threading.Lock`` would be wrong
        here — ``next()`` is synchronous (called from ``auth_headers``)
        and cannot ``await`` an ``asyncio.Lock``, while a threading lock
        risks blocking the event loop.

        Returns the previous key count if it changed (so the caller can
        warn about affinity disruption), or ``None`` if unchanged.
        """
        new = [k.strip() for k in keys_csv.split(",") if k.strip()]
        if not new:
            return None
        old_count = len(self._keys)
        self._keys = new
        self._idx = self._idx % len(new)
        return old_count if old_count != len(new) else None

    def next(self, refused: frozenset[str] = frozenset()) -> str:
        """Return the next usable API key.

        A key the configured predicate rejects (for example one a quota probe
        demoted until its window resets) is skipped exactly like an absent
        key.  If every key is rejected the ring falls back to plain
        round-robin: a demotion is advisory, and refusing here would take the
        whole provider out of service on a stale reading. On failover, refused
        fingerprints are a hard exclusion; an exhausted ring cannot fall back.
        """
        if not self._keys:
            raise ValueError("No API keys configured")
        n = len(self._keys)
        for offset in range(n):
            idx = (self._idx + offset) % n
            key = self._keys[idx]
            if self._is_usable(key, refused):
                self._idx = (idx + 1) % n
                return key
        if refused:
            raise NoUntriedCredential
        key = self._keys[self._idx]
        self._idx = (self._idx + 1) % n
        return key

    def select(self, identity: str, refused: frozenset[str] = frozenset()) -> str:
        """Return the key with the highest rendezvous hash score.

        Uses rendezvous hashing (highest random weight) so that
        adding or removing a key only disrupts ~1/n of existing
        mappings, preserving prompt-cache locality across key
        refreshes.

        Like :meth:`next`, never fall back to a refused credential. Unlike
        :meth:`next`, this does not advance the round-robin counter.
        """
        if not self._keys:
            raise ValueError("No API keys configured")
        candidates = [k for k in self._keys if self._is_usable(k, refused)]
        if not candidates:
            if refused:
                raise NoUntriedCredential
            candidates = self._keys
        if len(candidates) == 1:
            return candidates[0]
        best_key = candidates[0]
        best_score = hashlib.sha256(f"{identity}\0{candidates[0]}".encode()).digest()
        for key in candidates[1:]:
            score = hashlib.sha256(f"{identity}\0{key}".encode()).digest()
            if score > best_score:  # bytes comparison is lexicographic
                best_score = score
                best_key = key
        return best_key

    def contains_only(self, value: str) -> bool:
        """True when the ring holds exactly one key equal to *value*."""
        return len(self._keys) == 1 and self._keys[0] == value

    def __len__(self) -> int:
        return len(self._keys)


# ---------------------------------------------------------------------------
# Provider descriptor
# ---------------------------------------------------------------------------


# Version-prefix segments that may appear at the end of base_url AND
# at the start of a url_template path, causing duplication.
VERSION_SUFFIXES = re.compile(r"/v\d+(?:beta\d?)?$", re.IGNORECASE)


def normalize_base_url(base_url: str, url_template: str) -> str:
    """Strip trailing version prefix from *base_url* when it would
    duplicate the start of *url_template*.

    Example: ``base_url="https://api.openai.com/v1"`` with
    ``url_template="{base_url}/v1/embeddings"`` → strips ``/v1`` from
    base_url to avoid ``/v1/v1/embeddings``.

    Templates like ``"{base_url}/chat/completions"`` (no version prefix
    after ``{base_url}``) are left alone — the ``/v1`` in base_url is
    needed.
    """
    m = VERSION_SUFFIXES.search(base_url)
    if not m:
        return base_url
    suffix = m.group()  # e.g. "/v1", "/v1beta", "/v3"
    # Check if the template path (after {base_url}) starts with the same segment
    tpl_path = (
        url_template.split("{base_url}", 1)[-1] if "{base_url}" in url_template else ""
    )
    if tpl_path.startswith(suffix + "/") or tpl_path == suffix:
        return base_url[: m.start()]
    return base_url


class ProviderInfo:
    """Runtime representation of a single configured provider.

    Encapsulates base_url, key rotation, auth-header construction,
    and upstream URL building.
    """

    def __init__(
        self,
        name: str,
        *,
        config_name: str | None = None,
        credential_scope: str | None = None,
        api_key: str,
        base_url: str,
        auth_header_fn: AuthHeaderFn,
        url_template: str,
        stream_url_template: str | None = None,
        proxy_url: str | None = None,
        timeout: float | None = None,
        token_command: list[str] | None = None,
        token_refresh_interval: int = 3600,
        token_command_env: str | None = None,
        token_input: str = "",
        auth_exchange: Any | None = None,
        auth_context: Any | None = None,
        keyless: bool = False,
        session_header: str | None = None,
        credential_token: str | None = None,
        credential_source: str = "static_key",
        extra_headers: dict[str, str] | None = None,
        request_header: str | None = None,
        session_id_format: str | None = None,
        request_id_format: str | None = None,
        stream_required: bool = False,
        transport: str = "http",
        transport_owner: str | None = None,
        acp_argv: tuple[str, ...] | None = None,
        acp_env: dict[str, str] | None = None,
        acp_env_unset: tuple[str, ...] = (),
        acp_session_meta: dict[str, Any] | None = None,
        transport_options: Mapping[str, Any] | None = None,
        acp_argv_custom: bool = False,
        acp_harden: bool = True,
        acp_state_dir: str | None = None,
        managed_acp_state_dir: str | None = None,
        managed_auth_state_dir: str | None = None,
        acp_processes: int = 1,
        acp_max_sessions: int | None = None,
        acp_session_ttl: float | None = None,
        quota_probe_id: str | None = None,
        quota_url: str | None = None,
        quota_in_band: bool = False,
        quota_probes: tuple[Any, ...] = (),
        quota_local_argv: tuple[str, ...] = (),
        quota_local_env: dict[str, str] | None = None,
        quota_local_timeout: float = 30.0,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(
                f"Provider '{name}': base_url must start with http:// or https://, "
                f"got '{base_url}'"
            )
        self.name = name
        # The provider's key in the config (``"chatgpt-personal"``), as opposed
        # to *name*, which is the base format.  Routing state that belongs to
        # one configured provider — the continuous-429 counters, say — keys on
        # this: two entries may serve the same format and must not share it.
        self.config_name = config_name or name
        self.credential_scope = credential_scope or self.config_name
        self.base_url = normalize_base_url(base_url.rstrip("/"), url_template)
        self.key_ring = KeyRing(api_key)
        self._auth_header_fn = auth_header_fn
        self._url_template = url_template
        self._stream_url_template = stream_url_template
        self.proxy_url = proxy_url
        self.timeout = timeout
        self._refused_credentials: frozenset[str] = frozenset()
        self._affinity_identity: str | None = None
        self.token_command = token_command
        self.token_refresh_interval = token_refresh_interval
        # When the shim's exchange takes the operator's key as input, the key
        # is handed to the command under this variable and never sent upstream
        # itself; ``key_ring`` holds the command's output instead.
        self.token_command_env = token_command_env
        self.token_input = token_input
        # The shim-shipped credential exchange, for a vendor whose credential
        # is not one argv away (an OAuth profile).  Mutually exclusive with
        # ``token_command``: a provider-level command wins, and the builder
        # attaches only one of the two.  The context is built once, from the
        # provider's config, and handed to the exchange both when its account
        # identity is read at config time and when the credential is minted.
        self.auth_exchange = auth_exchange
        self.auth_context = auth_context
        # The credential state itself is stored here; :attr:`token_status`
        # reads through to ``credential_owner`` when this object has none of
        # its own.
        self._token_status: dict[str, Any] | None = None
        # The provider entry that mints this object's credential, when this is
        # a second endpoint of the same provider (a typed endpoint).  It shares
        # that entry's key ring, so one mint serves every endpoint and the
        # seeding/refresh loops keep exactly one owner per credential source.
        self.credential_owner: ProviderInfo | None = None
        self.keyless = keyless
        # Per-conversation session header (name declared by the shim, value
        # derived per request in gateway.proxy).  ``session_id`` stays None
        # until the request pipeline sets it; both must be present to emit.
        self.session_header = session_header
        self.session_id: str | None = None
        # Opaque digest of the credential source, or ``None`` when the provider
        # has no stable one.  Compared by :meth:`account_token` to detect two
        # providers that front the same upstream account.  Never the raw key.
        self.credential_token = credential_token
        # Where the credential comes from, as the admin editor must name it:
        # ``static_key``, ``config_command``, ``shim_command`` or
        # ``auth_exchange``.  A provider-level ``token_command`` outranks a
        # shim's declaration, which is why the builder decides this rather than
        # the panel guessing from the shim.
        self.credential_source = credential_source

        # Static headers a shim adds to every upstream request (a client
        # fingerprint, for instance) and the per-request identifier header.
        self.extra_headers = dict(extra_headers or {})
        self.request_header = request_header
        # ``"opencode"`` mints OpenCode's canonical identifiers; ``None`` keeps
        # the plain sha256 session id the session stage derives.
        self.session_id_format = session_id_format
        self.request_id_format = request_id_format
        # A shim whose upstream only answers SSE: the non-streaming handler
        # forces streaming and reassembles the reply.
        self.stream_required = stream_required
        # Which transport carries this provider's requests.  ``"http"`` posts
        # a JSON body; ``"acp"`` runs a local agent CLI over stdio.  The
        # gateway picks the transport by this name, so a provider that names
        # one it has not got fails at config load, not on its first request.
        self.transport = transport
        # The extension that provides ``transport``; ``None`` for a built-in.
        # Two extensions may declare the same id, so the owner is part of the
        # lane's identity (:attr:`transport_key`).
        self.transport_owner = transport_owner
        # The agent command an ``acp`` transport starts, when the shim
        # declares one; ``None`` takes the transport's default.
        self.acp_argv = acp_argv
        # Environment overrides layered over the gateway's own environment
        # when the agent process starts, so PATH and the agent's login store
        # survive while a vendor-specific switch takes effect.
        self.acp_env = dict(acp_env or {})
        # Names removed from the inherited environment before the overrides
        # apply.  Claude Code reads ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL
        # from its environment ahead of the stored subscription, so a gateway
        # process that has them would silently bill the API instead.
        self.acp_env_unset = tuple(acp_env_unset or ())
        # Extra ``_meta`` the shim declares for ``session/new`` /
        # ``session/load`` / ``session/resume``.  A vendor whose agent reads a
        # tool switch from the request (Claude's ``disableBuiltInTools``)
        # declares it in the shim; one whose profile already disables tools
        # leaves it empty.
        self.acp_session_meta = dict(acp_session_meta or {})
        # The lane's own options, after the entry is overlaid on the shim's.
        # Opaque here: the transport named in ``transport`` validates them.
        self.transport_options: Mapping[str, Any] = dict(transport_options or {})
        # Whether the operator wrote ``acp_argv`` in the provider entry (as
        # opposed to the shim declaring it).  Whether that command still gets
        # the gateway-owned profile is :attr:`acp_harden`'s decision: the
        # command names an install, not a profile.
        self.acp_argv_custom = acp_argv_custom
        # Whether the transport may give this lane's agent the gateway-owned
        # profile.  True even for an operator-supplied command: the profile
        # carries the sign-in store and the tool gate, so a version switch
        # must not drop them.  ``acp.harden: false`` is the opt-out.
        self.acp_harden = acp_harden
        # Where the gateway keeps this provider's agent profile (its own
        # ``--gemini-dir`` for ``agy``); ``None`` takes the transport's
        # per-user default.
        self.acp_state_dir = acp_state_dir
        # The profiles this entry *owns*: the gateway chose the path, so a
        # rename may move it and a delete may remove it.  ``None`` for an
        # operator's own ``acp.home`` / ``--gemini-dir`` and for a lane with
        # no shim exchange.  The admin lifecycle reads these; the transport
        # itself never moves a profile.
        self.managed_acp_state_dir = managed_acp_state_dir
        self.managed_auth_state_dir = managed_auth_state_dir
        # How many agent processes this provider may run, and the two bounds
        # on the sessions they hold.  All three default from the transport;
        # ``None`` means "keep the default", which is why they are not
        # normalised here.
        self.acp_processes = max(1, int(acp_processes or 1))
        self.acp_max_sessions = acp_max_sessions
        self.acp_session_ttl = acp_session_ttl
        # The conversation this request belongs to, when the client declared
        # one.  Only an ``acp`` lane reads it: its agent keeps a conversation
        # inside a session of its own, so the id is what decides reuse.  A
        # *derived* id never reaches here — an agent session keyed on a guess
        # would hand one conversation's transcript to another.
        self.acp_conversation_id: str | None = None

        # Quota probe declaration and the shim's implementations.  The
        # declaration names one probe; ``bind_provider_quota`` resolves it to
        # ``quota_probe_impl`` / ``quota_usage_url`` (or records why not).
        self.quota_probe_id = quota_probe_id
        self.quota_url = quota_url
        # True for a lane that exposes no usage endpoint: the probe is bound
        # for its in-band classifier only.
        self.quota_in_band = quota_in_band
        self.quota_probes = tuple(quota_probes)
        # A lane whose allowance is only readable by its own CLI names the
        # command here; ``quota_probe_impl.parse_local`` decodes its output.
        self.quota_local_argv = tuple(quota_local_argv)
        self.quota_local_env = dict(quota_local_env or {})
        self.quota_local_timeout = float(quota_local_timeout)
        self.quota_probe: str | None = None
        self.quota_probe_impl: Any | None = None
        self.quota_usage_url: str | None = None
        self.quota_unsupported: str | None = None
        self.quota_identity = credential_token
        # Seconds between background polls, as the operator declared it.  Zero
        # means "on demand only".  The router reads it to keep a reading's
        # freshness window from being shorter than the poll that produces it.
        self.quota_interval = 0
        # Set by ``gateway.quota.service.bind_provider_quota``: says whether
        # the provider (not one key) is cooling down.
        self.quota_provider_blocked: Callable[[], bool] | None = None
        # Where this lane's reported allowance goes.  ``None`` takes the process
        # store; the quota layer binds its own.
        self.lane_allowance: LaneAllowanceSink | None = None

    # -- readiness ----------------------------------------------------------

    @property
    def token_status(self) -> dict[str, Any] | None:
        """The latest mint result for this provider's credential.

        A typed endpoint holds no status of its own: it reads the owner's,
        because the owner is what mints and refreshes.  Reading through — not
        copying at build time — is what keeps the panel's "last refresh" and
        "last error" describing the credential as it is now rather than as it
        was when the config was parsed.
        """
        if self._token_status is None and self.credential_owner is not None:
            return self.credential_owner.token_status
        return self._token_status

    @token_status.setter
    def token_status(self, value: dict[str, Any] | None) -> None:
        # A write is forwarded for the same reason a read is: the status
        # describes the credential, and the owner is where the credential
        # lives.  A reactive refresh triggered by a typed endpoint's own 401
        # therefore lands on the provider card, not on a hidden copy.
        if self.credential_owner is not None:
            self.credential_owner.token_status = value
            return
        self._token_status = value

    @property
    def auth_state_dir(self) -> str | None:
        """Directory the shim's exchange may persist its record in, if any."""
        return getattr(self.auth_context, "state_dir", None)

    @property
    def mints_credential(self) -> bool:
        """Whether the gateway must obtain this provider's credential itself.

        True for either form of the declaration: the argv ``token_command``
        and the shim's ``auth.py`` exchange.  Every caller that used to test
        ``token_command is not None`` means this question — startup seeding,
        the background refresher, the reactive 401 retry, and the admin
        fallbacks that render a provider as "waiting for its token".

        A keyless lane never mints, even when its shim ships an exchange: a
        ``vendor_managed`` exchange drives the vendor CLI's own sign-in and
        leaves the credential in that CLI's store, so there is nothing for the
        gateway to seed or refresh.
        """
        return not self.keyless and (
            self.token_command is not None or self.auth_exchange is not None
        )

    def minting_owner(self) -> ProviderInfo:
        """The entry in the credential-owner chain that mints this credential.

        A flat provider owns its declaration.  A typed face shares from its
        provider entry, and when that entry belongs to a group it in turn
        shares from the channel that signs in, so the chain can be two links
        long.  Callers that must refresh the credential (the 401 retry, the
        admin buttons) ask this rather than reading
        :attr:`mints_credential` on the request's own info, which a non-owner
        link answers ``False`` to.

        Returns:
            The first entry in the chain that mints, or the last link when
            none does (its :attr:`mints_credential` then answers ``False``).
            The walk is bounded so a mis-built cycle cannot hang a request.
        """
        seen: set[int] = set()
        current: ProviderInfo | None = self
        last: ProviderInfo = self
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            last = current
            if current.mints_credential:
                return current
            current = current.credential_owner
        return last

    @property
    def credentials_pending(self) -> bool:
        """Whether the initial token fetch has not completed yet.

        The key ring still holds the deferred sentinel, so any request would
        send a placeholder as its credential.  This is the startup question
        alone: a provider that is merely rate-limited or spent is *not*
        pending, and callers that say "still starting up" must ask this rather
        than :attr:`ready`.
        """
        return self.key_ring.contains_only(TOKEN_PENDING_SENTINEL)

    @property
    def transport_key(self) -> str:
        """The key of this provider's lane in ``app.transports``."""
        owner = getattr(self, "transport_owner", None)
        return self.transport if owner is None else f"{owner}:{self.transport}"

    # -- public helpers used by the proxy -----------------------------------

    def account_token(self, provider_name: str) -> str:
        """Return an opaque identity for this provider's upstream account.

        Two providers whose tokens are equal front the same account.  A
        provider with no stable credential (keyless, or an unresolved key)
        gets a unique token keyed on *provider_name*, so it never groups.

        Args:
            provider_name: The gateway provider's config key.  Used only for
                the ungroupable fallback; ``self.name`` holds the base type.

        Returns:
            The credential digest, or ``@{provider_name}`` when there is none.
        """
        if not self.credential_token:
            return f"@{provider_name}"
        return self.credential_token

    def auth_headers(self) -> dict[str, str]:
        """Return auth headers using the next rotated or affinity-selected key.

        A keyless provider builds its headers without the key ring, so it
        never raises "No API keys configured".
        """
        if self.keyless:
            _ACTIVE_CREDENTIAL.set(None)
            return self._auth_header_fn("")
        if self._affinity_identity is not None:
            key = self.key_ring.select(
                self._affinity_identity, self._refused_credentials
            )
        else:
            key = self.key_ring.next(self._refused_credentials)
        _ACTIVE_CREDENTIAL.set(key)
        return self._auth_header_fn(key)

    def auth_headers_for(self, key: str) -> dict[str, str]:
        """Build auth headers for one specific key.

        Used by the quota probe, which must read every key rather than the
        one the next request would rotate to.  Does not touch the
        per-request active-credential record.
        """
        if self.keyless:
            return self._auth_header_fn("")
        return self._auth_header_fn(key)

    def record_lane_reading(self, update: dict[str, Any]) -> bool:
        """Persist one allowance reading a process lane's turn reported.

        A process transport reads the upstream's rate-limit headers itself and
        hands the shaped update here; the gateway owns the lane's profile and
        its in-memory reading, so the transport needs no gateway import.

        Args:
            update: A ``session/update`` shaped mapping.

        Returns:
            Whether the update carried an allowance.
        """
        return self._lane_sink().record(update, self)

    def lane_reading(self) -> Any | None:
        """Return this lane's last stored allowance reading, if any."""
        return self._lane_sink().reading(self)

    def _lane_sink(self) -> LaneAllowanceSink:
        """The sink this lane's allowance goes to: the one bound, else none."""
        return self.lane_allowance if self.lane_allowance is not None else UNBOUND

    def active_key(self) -> str | None:
        """Return the credential this request went out with, if any."""
        return _ACTIVE_CREDENTIAL.get()

    def active_credential_id(self) -> str | None:
        """Identify the selected key without exposing it to the router."""
        key = self.active_key()
        return credential_fingerprint(key) if key and not self.keyless else None

    def request_headers(self) -> dict[str, str]:
        """Return the per-request identifier header, if the shim declared one.

        The value is minted per upstream request, not per conversation: an
        upstream that validates it expects a fresh one each time.
        """
        if not self.request_header:
            return {}
        seq = next(_REQUEST_SEQ)
        seed = f"{self.session_id or ''}:{seq}"
        if self.request_id_format == "opencode":
            value = opencode_identifier("msg", seed, counter=seq)
        else:
            value = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]
        return {self.request_header: value}

    def session_headers(self) -> dict[str, str]:
        """Return the per-conversation session header, if configured.

        Empty until both the shim-declared header name and a derived
        ``session_id`` are present, so a provider that needs no session header
        (or a request that never reached derivation) contributes nothing.
        """
        if self.session_header and self.session_id:
            return {self.session_header: self.session_id}
        return {}

    def upstream_url(self, model: str, *, stream: bool = False) -> str:
        """Build the upstream URL for the given model."""
        tpl = (
            self._stream_url_template
            if (stream and self._stream_url_template)
            else self._url_template
        )
        return tpl.format(base_url=self.base_url, model=model)

    def with_url_templates(
        self,
        url_template: str | None = None,
        stream_url_template: str | None = None,
    ) -> ProviderInfo:
        """Return a shallow copy with overridden URL template(s).

        The new instance shares the same :class:`KeyRing` (round-robin
        state is preserved).  Fields not overridden keep their current
        values.
        """
        import copy

        clone = copy.copy(self)
        if url_template is not None:
            clone._url_template = url_template
        if stream_url_template is not None:
            clone._stream_url_template = stream_url_template
        return clone

    def with_timeout(self, timeout: float | None) -> ProviderInfo:
        """Return a shallow copy with an overridden timeout.

        The new instance shares the same :class:`KeyRing`.
        Returns ``self`` unchanged if *timeout* is ``None``.
        """
        if timeout is None:
            return self
        import copy

        clone = copy.copy(self)
        clone.timeout = timeout
        return clone

    def without_credentials(self, refused: frozenset[str]) -> ProviderInfo:
        """Exclude this request's refused fingerprints without changing the shared ring."""
        if not refused:
            return self
        import copy

        clone = copy.copy(self)
        clone._refused_credentials = refused
        return clone

    def with_affinity(self, identity: str | None) -> ProviderInfo:
        """Return a shallow copy with affinity-based key selection.

        When *identity* is set, :meth:`auth_headers` uses
        :meth:`KeyRing.select` (rendezvous hashing) instead of
        round-robin :meth:`KeyRing.next`.
        The new instance shares the same :class:`KeyRing`.
        Returns ``self`` unchanged if *identity* is ``None`` or empty.
        """
        if not identity:
            return self
        import copy

        clone = copy.copy(self)
        clone._affinity_identity = identity
        return clone

    def with_session(self, session_id: str | None) -> ProviderInfo:
        """Return a shallow copy with a derived per-conversation session id.

        The new instance shares the same :class:`KeyRing` and affinity state.
        Returns ``self`` unchanged when *session_id* is empty or the provider
        declares no session header, so callers can apply it unconditionally.
        """
        if not session_id or not self.session_header:
            return self
        import copy

        clone = copy.copy(self)
        clone.session_id = session_id
        return clone

    def with_acp_conversation(self, conversation_id: str | None) -> ProviderInfo:
        """Return a shallow copy naming the conversation an ACP lane serves.

        Only an agent-served lane reads it.  Returns ``self`` unchanged when
        *conversation_id* is empty or the lane is not ACP, so a caller can
        apply it unconditionally.
        """
        if not conversation_id or self.transport != "acp":
            return self
        import copy

        clone = copy.copy(self)
        clone.acp_conversation_id = conversation_id
        return clone


# ---------------------------------------------------------------------------
# Per-provider auth header builders
# ---------------------------------------------------------------------------


def opencode_identifier(prefix: str, seed: str, *, counter: int = 1) -> str:
    """Mint an OpenCode-shaped identifier (``ses_``/``msg_``).

    OpenCode's free lane validates the identifier's *value*: it decodes the
    first six bytes back into a timestamp and refuses one outside a recent
    window.  The layout is ``~((unix_ms << 12) | counter)`` truncated to 48
    bits, hex-encoded, followed by 14 base62 characters.  The timestamp is
    anchored to the current UTC day minus a seed-derived offset, so the value
    is stable for every request of one conversation within a day and stays
    inside the window as time passes.

    Args:
        prefix: ``"ses"`` or ``"msg"``.
        seed: Conversation seed; only its digest is used.
        counter: 12-bit counter mixed into the timestamp half.

    Returns:
        The identifier, e.g. ``ses_02f1c3d4e5ffeeAb12Cd34Ef56Gh``.
    """
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    day_start_ms = (int(_time_now() // 86400) - 1 - (digest[0] % 25)) * 86400 * 1000
    payload = ~(((day_start_ms // 1000 * 1000) << 12) | (counter & 0xFFF))
    payload &= (1 << 48) - 1
    head = payload.to_bytes(6, "big").hex()
    suffix = "".join(_BASE62[b % 62] for b in digest[:14])
    return f"{prefix}_{head}{suffix}"


def _time_now() -> float:
    """Return the current epoch seconds (indirection keeps the mint testable)."""
    import time

    return time.time()


def no_auth(_api_key: str) -> dict[str, str]:
    """Auth header builder for keyless upstreams: sends no credential."""
    return {}


def openai_auth(api_key: str) -> dict[str, str]:
    """Build a Bearer-token Authorization header for *api_key*."""
    return auth_headers("openai", api_key)


def anthropic_auth(api_key: str) -> dict[str, str]:
    """Build Anthropic's API-key headers for *api_key*."""
    return auth_headers("anthropic", api_key)


def google_auth(api_key: str) -> dict[str, str]:
    """Build Google's API-key header for *api_key*."""
    return auth_headers("google", api_key)
