"""The credential-exchange contract, owned by the shim layer.

A shim's ``connection.token_command`` describes an exchange that fits in an
argv: the gateway runs a program and reads a string off its stdout.  That is
enough for a key that is swapped for a short-lived token (AskSage) and for a
credential a helper already keeps on disk (ALCF), but not for an OAuth
profile: an interactive first run, a rotating refresh token, a record rather
than one string, and several identities per installation.

So a shim that needs more ships ``auth.py`` next to its ``provider.yaml`` —
the same trust level and the same loading path as ``transforms.py`` and
``quota.py`` — and exports ``EXCHANGE``.  The module owns the vendor's facts
(registration, PKCE, the credential store, rotation); the gateway owns *when*
the credential is minted (startup seed, scheduled refresh, reactive retry on
401) and where it goes (the key ring, and from there the auth header).

One call, not three
~~~~~~~~~~~~~~~~~~~

There is a single ``credential()`` rather than separate ``seed`` and
``refresh`` entry points because the gateway never distinguishes them: a
credential is either usable *now* or it is not.  Splitting the two would let a
shim implement one and forget the other, which is exactly the failure the
contract exists to prevent.  Rotating a refresh token, if the vendor does,
happens inside the same call.

Sync versus async
~~~~~~~~~~~~~~~~~

``credential()`` is a coroutine: an exchange that talks to a token endpoint
uses whatever HTTP client the shim chooses (the core distribution has no
dependencies).  ``account_id()`` and ``needs_interactive_setup()`` are
synchronous and must read local state only — the gateway calls them while
building a config, outside any event loop.

This direction is deliberate: ``shims`` must never import ``gateway``, and the
loader executes every shim's ``auth.py`` while building the registry.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

#: The shape a declared input's ``key`` must have.  The value is stored on a
#: provider entry and rendered as an element id, so it has to be a plain
#: identifier — and it has to be *this* rule everywhere: the loader validates
#: against it, and the panel drops what fails it.  Two spellings of "valid
#: key" is how a shim loads and then renders no form.
FIELD_KEY_PATTERN = r"^[A-Za-z0-9_.-]{1,64}$"
FIELD_KEY_RE = re.compile(FIELD_KEY_PATTERN)

#: How many inputs one credential may declare.  More than this is a record,
#: and a record belongs in the exchange's own store, not a form.
FIELD_LIMIT = 8

#: The longest value or descriptive string a field may carry.  Descriptions
#: are clipped to it; a *value* longer than it is refused rather than
#: truncated, because a silently shortened credential fails at the vendor.
FIELD_TEXT_LIMIT = 200

#: The role every caller means by "the credential": what a model request
#: sends.  Other roles are vendor-defined and served only by an exchange that
#: implements ``credential_for``.
DEFAULT_CREDENTIAL_ROLE = "api_key"


class AuthExchangeError(Exception):
    """The exchange could not produce a credential right now.

    Raised for a vendor refusal, an unreadable record, a failed refresh — the
    conditions a later attempt may get past.
    """


class InteractiveSetupRequired(AuthExchangeError):
    """No credential exists yet, and a human has to complete a sign-in.

    Distinguishable from a transient failure so the gateway can report "this
    provider needs an interactive sign-in" instead of retrying, or letting
    every request fail upstream with a 401.
    """


@dataclass(frozen=True, slots=True)
class AuthContext:
    """What the gateway tells an exchange about the provider it serves.

    Attributes:
        provider: The gateway provider name (the config key), so a shim can
            keep one record per configured provider.
        config: The provider's own config entry, read-only.  An exchange may
            read vendor-specific knobs the gateway does not model.
        state_dir: A directory the exchange may write its credential record
            to.  ``None`` when the gateway has no data directory configured;
            the exchange then picks its own default — which **must** include
            :attr:`provider`, because two providers of one shim are two
            accounts and that directory is the only thing keeping their
            records apart.
        input_key: The operator's ``api_key``, for an exchange that consumes
            it (see :attr:`AuthExchange.consumes_key`).  Empty otherwise.
    """

    provider: str
    config: Mapping[str, Any] = field(default_factory=dict)
    state_dir: str | None = None
    input_key: str = ""


@runtime_checkable
class AuthExchange(Protocol):
    """The contract a shim's ``auth.py`` implements.

    Attributes:
        kind: Short label for the exchange form, e.g. ``"oauth"`` or
            ``"command"``.  Reported to the operator; no behavior depends on
            it.
        consumes_key: Whether :attr:`AuthContext.input_key` is an *input* to
            the exchange.  When ``True`` the operator's ``api_key`` is legal
            beside the exchange and is handed to it; when ``False`` the two
            are alternative sources for one slot and a config that sets both
            is rejected.

    A vendor may issue more than one credential, each accepted by a different
    plane.  The model credential is the one every caller already means; a
    second one is served by an **optional** ``credential_for(ctx, role)``,
    which is deliberately not a protocol member: a protocol member would make
    ``isinstance`` fail for every shim that predates it.  Call
    :func:`credential_for` rather than the member, so the fallback is one
    rule.

    An exchange may optionally implement synchronous ``next_refresh_at(ctx)``.
    It reads local state only and returns the desired refresh time as finite
    Unix epoch seconds, or ``None`` when no deadline is known.  The gateway
    refreshes at the earlier of the deadline and the configured interval.  It
    uses the configured interval when the method is absent, returns
    no deadline, fails, or returns an invalid value.  It retries failures or
    an unchanged overdue deadline with a bounded delay.  This method is not a
    protocol member, so existing exchanges remain compatible.

    An exchange may also declare ``vendor_managed = True``.  That says the
    vendor's own CLI owns the credential (a subscription sign-in kept in the
    CLI's store, for example), so the gateway must not mint one: the exchange
    is used only for the admin sign-in surface, and the lane remains keyless.
    The attribute is optional and read with ``getattr``; an exchange that
    omits it mints a credential exactly as before.  A vendor-managed exchange
    belongs beside a ``keyless: true`` manifest — the gateway refuses to build
    the provider otherwise, because a lane that expects a gateway token has no
    token to send.  A provider entry may not add ``token_command`` either: that
    would mint a gateway token again, so the builder refuses it too.

    An exchange whose :meth:`install` takes a single JSON record may also
    describe that record to the admin panel.  Both members are optional and
    read with ``getattr``, so an exchange that omits them keeps the generic
    textarea: ``record_template()`` returns a JSON object text that the panel
    pre-fills in the install box for the operator to edit, and
    ``record_help()`` returns the instructions shown beside that box (a
    string, or a mapping of language code to string like ``hint_msg``).
    Neither is a credential: the operator still supplies the real values.
    """

    kind: str
    consumes_key: bool

    def needs_interactive_setup(self, ctx: AuthContext) -> bool:
        """Whether a human must sign in before a credential can exist.

        Must read local state only.  Called on the config-build path.
        """
        ...

    def setup_state_is_authoritative(self, ctx: AuthContext) -> bool:
        """Whether a ``True`` above is proof, not just absent evidence.

        A vendor-managed lane can keep its sign-in where the gateway cannot
        read it (the CLI's own store).  "No account visible" then also covers
        a terminal sign-in, so a readiness probe must not skip the turn on it.

        Returns:
            ``True`` when the exchange can tell a missing sign-in from an
            unreadable one; ``False`` when it cannot.
        """
        ...

    async def credential(self, ctx: AuthContext) -> str:
        """Return a usable credential, minting or refreshing as needed.

        Returns:
            The credential to send upstream — for a bearer-token upstream, the
            access token itself.  An exchange that keeps a richer record
            (refresh token, expiry, scopes) stores it under
            :attr:`AuthContext.state_dir` and returns the access token.

        Raises:
            InteractiveSetupRequired: No record exists and a sign-in is
                needed.
            AuthExchangeError: The exchange failed for another reason.
        """
        ...

    def account_id(self, ctx: AuthContext) -> str | None:
        """Return an opaque identity of the account this provider fronts.

        Two providers with the same non-empty identity are assumed to share
        one upstream account.  Must read local state only, and must not be the
        credential itself (the gateway hashes what this returns).  ``None``
        means "no stable identity", which keeps the provider out of account
        grouping.
        """
        ...

    def install(self, ctx: AuthContext, record: Mapping[str, Any]) -> Mapping[str, Any]:
        """Adopt a credential record produced somewhere else.

        The interactive run cannot always happen on the gateway host: an
        operator signing in on their own machine has a browser and the
        gateway's loopback listener does not.  So the gateway accepts the
        finished record over its authenticated admin API and hands it to the
        exchange, which alone knows the record's shape and where it lives.

        Implementations must validate what they are given and must never
        return a token.  This is optional: an exchange that cannot be handed a
        record simply does not implement it, and the gateway refuses for it.

        Returns:
            A summary safe to render in a UI — identity, expiry, scopes — and
            never the credential.

        Raises:
            AuthExchangeError: The record is malformed or was refused.
        """
        ...

    def describe(self, ctx: AuthContext) -> Mapping[str, Any] | None:
        """Return the stored credential's token-free summary, or ``None``.

        Optional, like :meth:`install`.  What an admin panel can show without
        touching the credential: who is signed in, and until when.

        ``expires_at``, when present, is **epoch seconds** — the panel renders
        it as a wall-clock time and reads a missing or unparsable value as "no
        expiry to show", so a summary that used another unit would silently
        lose the row rather than print it.
        """
        ...

    def fields(self) -> tuple[Mapping[str, Any], ...]:
        """The inputs this exchange's :meth:`install` accepts, for a UI form.

        An exchange whose setup is more than one pasted blob — AskSage needs
        the account email beside the key — describes those inputs here so the
        panel can render a form instead of a JSON textarea.  Each entry is a
        mapping with:

        * ``key`` (required): the record key the value is sent under.
        * ``label`` (required): what the operator sees.
        * ``placeholder``: an example, not a secret.
        * ``help``: one sentence under the input.
        * ``required``: ``True`` when the field must be filled; the panel
          refuses a save that leaves it empty.

        None of these is a secret, and no other key is accepted: the panel
        writes the values into the provider entry and the exchange reads them
        back, so a credential belongs in ``api_key`` or the exchange's own
        record.  An entry that fails :data:`FIELD_KEY_RE` or a block with more
        than :data:`FIELD_LIMIT` entries is refused at load.

        Values are strings and are shown verbatim, so an exchange fills them
        itself rather than echoing anything the operator typed.  These are the
        same rules the loader applies to a ``fields:`` block, so a code
        declaration and a YAML one fail the same way instead of one rendering
        and the other vanishing.

        Prefer the shim's ``fields:`` block: it declares the same list as
        data, so the form changes without touching this module.  This member
        stays for a shim that already ships a code declaration, and its
        entries are merged under the YAML ones, key by key.

        Optional: an exchange that takes a single opaque record returns an
        empty tuple, and the panel keeps the textarea path.
        """
        ...

    def revoke(self, ctx: AuthContext) -> bool:
        """Sign out: remove the record, revoking upstream when the vendor allows.

        The other side of :meth:`login`.  A vendor that issues revocable
        tokens should call its revocation endpoint before dropping the record;
        one that does not simply forgets it.  What must not happen is a record
        removed locally while the grant stays live upstream, which is why this
        returns whether the vendor side was actually revoked — a caller can say
        "signed out" or "forgotten locally" and mean it.

        Implementations must remove the record **before** attempting the
        network call, and under whatever lock protects it from a concurrent
        refresh: a refresh that read the old record just before a delete would
        otherwise write it back afterwards, leaving a signed-out provider
        holding a live grant.  Removal must happen even when the network call
        fails — the operator asked for it gone.

        ``needs_interactive_setup()`` is how the gateway decides whether a
        sign-out removed anything (`removed` in the response).  An exchange
        whose record bookkeeping it does not reflect should override it
        alongside this member; otherwise the endpoint under-reports a
        successful sign-out as "nothing removed".

        Optional, like :meth:`install`: an exchange that keeps no record of its
        own does not implement it.

        Returns:
            ``True`` when the grant was revoked upstream, ``False`` when only
            local state was removed.

        Raises:
            AuthExchangeError: The record could not be removed at all.
        """
        ...

    def login(self, ctx: AuthContext) -> Mapping[str, Any]:
        """Run the interactive sign-in and return the finished record.

        The other half of :meth:`install`: a record has to be *produced*
        somewhere a browser exists, and that is not the gateway host.  This
        call is blocking and needs an operator watching — a browser opens and
        a loopback listener waits — so the gateway never calls it; the CLI
        does, on the operator's machine, and what it returns is what the admin
        API accepts.

        Optional, like :meth:`install`: an exchange with no browser flow does
        not implement it.

        Returns:
            The record, token-free only if the vendor's flow allows it — it
            *is* the credential.  The caller hands it straight to
            :meth:`install` and must not log it.

        Raises:
            AuthExchangeError: The sign-in failed, was refused, or timed out.
                The message is shown to the operator, so it must never carry
                the record — a vendor's error body is not under our control,
                and a message is a much easier thing to leak than a file.
        """
        ...

    def begin_login(self, ctx: AuthContext) -> Mapping[str, Any]:
        """Start a browser sign-in and return a token-free authorization URL."""
        ...

    def complete_login(self, ctx: AuthContext, callback_url: str) -> Mapping[str, Any]:
        """Finish a browser sign-in from the pasted callback URL."""
        ...


class BaseAuthExchange:
    """Defaults for the optional half of :class:`AuthExchange`.

    A shim's ``EXCHANGE`` may implement the protocol directly; subclassing
    this is only a convenience for an exchange that has nothing to say about
    interactive setup or account identity.
    """

    kind = "exchange"
    consumes_key = False

    def needs_interactive_setup(self, ctx: AuthContext) -> bool:
        """Return ``False``; override when sign-in is required."""
        return False

    def setup_state_is_authoritative(self, ctx: AuthContext) -> bool:
        """Return ``True``; override when local state cannot prove a sign-out."""
        return True

    def account_id(self, ctx: AuthContext) -> str | None:
        """Return ``None``; override for a provider with an account identity."""
        return None

    def describe(self, ctx: AuthContext) -> Mapping[str, Any] | None:
        """Return ``None``; override to show who is signed in."""
        return None

    def fields(self) -> tuple[Mapping[str, Any], ...]:
        """Return ``()``; override when :meth:`install` takes named inputs."""
        return ()

    def record_template(self) -> str:
        """Return ``""``; override with a JSON template for the record box."""
        return ""

    def record_help(self) -> str | Mapping[str, str]:
        """Return ``""``; override with instructions for the record box."""
        return ""

    def install(
        self, ctx: AuthContext, record: Mapping[str, Any]
    ) -> Mapping[str, Any]:  # pragma: no cover
        """Refuse: this exchange cannot adopt a record from elsewhere."""
        raise NotImplementedError

    def login(self, ctx: AuthContext) -> Mapping[str, Any]:  # pragma: no cover
        """Refuse: this exchange has no browser sign-in."""
        raise NotImplementedError

    def begin_login(self, ctx: AuthContext) -> Mapping[str, Any]:  # pragma: no cover
        """Refuse: this exchange has no web sign-in flow."""
        raise NotImplementedError

    def complete_login(
        self, ctx: AuthContext, callback_url: str
    ) -> Mapping[str, Any]:  # pragma: no cover
        """Refuse: this exchange has no web sign-in flow."""
        raise NotImplementedError

    def revoke(self, ctx: AuthContext) -> bool:  # pragma: no cover
        """Refuse: this exchange keeps no record to revoke."""
        raise NotImplementedError

    def can_install(self) -> bool:
        """Whether :meth:`install` was overridden.

        ``install`` exists on this class and raises, so "has the attribute" is
        the wrong question; this is the one to ask.
        """
        return type(self).install is not BaseAuthExchange.install

    def can_login(self) -> bool:
        """Whether :meth:`login` was overridden."""
        return type(self).login is not BaseAuthExchange.login

    def can_begin_login(self) -> bool:
        """Whether the exchange supports a server-side browser flow."""
        return type(self).begin_login is not BaseAuthExchange.begin_login

    def can_complete_login(self) -> bool:
        """Whether the exchange supports callback completion."""
        return type(self).complete_login is not BaseAuthExchange.complete_login

    def can_revoke(self) -> bool:
        """Whether :meth:`revoke` was overridden."""
        return type(self).revoke is not BaseAuthExchange.revoke

    async def credential(self, ctx: AuthContext) -> str:  # pragma: no cover
        """Mint a credential.  Every exchange must implement this."""
        raise NotImplementedError

    async def credential_for(self, ctx: AuthContext, role: str) -> str:
        """Return the credential this exchange serves for *role*.

        Override when the vendor issues more than one credential.  The
        default serves :data:`DEFAULT_CREDENTIAL_ROLE` from
        :meth:`credential` and refuses every other role, which is the honest
        answer for an exchange that has one credential.

        Raises:
            AuthExchangeError: This exchange serves no such role.
        """
        if role == DEFAULT_CREDENTIAL_ROLE:
            return await self.credential(ctx)
        raise AuthExchangeError(f"this shim serves no {role!r} credential")


async def credential_for(
    exchange: AuthExchange,
    ctx: AuthContext,
    role: str = DEFAULT_CREDENTIAL_ROLE,
) -> str:
    """Return the credential *exchange* serves for *role*.

    The one rule for a caller that does not know which exchange it has: an
    exchange that implements ``credential_for`` answers, one that predates the
    member serves the default role from :meth:`AuthExchange.credential`, and
    any other role is refused with the shim named as the reason.

    Args:
        exchange: The shim's exchange.
        ctx: The provider it serves.
        role: Which credential, as the caller names it.  ``"api_key"`` is the
            model credential.

    Raises:
        InteractiveSetupRequired: The credential does not exist yet and a
            human has to sign in.
        AuthExchangeError: The exchange failed, or serves no such role.
    """
    member = getattr(exchange, "credential_for", None)
    if callable(member):
        return await member(ctx, role)
    if role == DEFAULT_CREDENTIAL_ROLE:
        return await exchange.credential(ctx)
    raise AuthExchangeError(f"this shim serves no {role!r} credential")


__all__ = [
    "DEFAULT_CREDENTIAL_ROLE",
    "FIELD_KEY_PATTERN",
    "FIELD_KEY_RE",
    "FIELD_LIMIT",
    "FIELD_TEXT_LIMIT",
    "AuthContext",
    "AuthExchange",
    "AuthExchangeError",
    "BaseAuthExchange",
    "InteractiveSetupRequired",
    "credential_for",
]
