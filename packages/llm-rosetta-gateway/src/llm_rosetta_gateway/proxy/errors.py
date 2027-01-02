"""Upstream error mapping: passthrough, connection errors, 401, soft errors, stream errors."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from datetime import timezone
from email.utils import format_datetime, parsedate_to_datetime
from typing import TYPE_CHECKING, Any

from llm_rosetta_gateway._vendor.httpserver import Response

from llm_rosetta.api import (
    ErrorClassRule,
    ProviderType,
    SoftErrorPattern,
    ToolNameMap,
    resolve_format,
)
from llm_rosetta.contracts.routing import ResolvedRoute

from llm_rosetta_gateway.observability.capture import CapturedRequest, CaptureState
from llm_rosetta_gateway.observability.error_dump import dump_error

from ..error_codes.classes import (
    BODY_REJECTION_STATUSES,
    ErrorClass,
    status_rule,
)
from ..error_codes.envelopes import (
    classify_status,
    detect_api_format_from_provider,
    format_error_response,
)
from ..error_codes.matching import (
    AuthErrorKind,
    ToolSchemaLocator,
    UpstreamStreamError,
    annotate_tool_errors,
    classify_auth_error,
    classify_upstream_error,
    is_project_denial,
    match_error_class,
    match_soft_error as _check_soft_errors,
    rewrite_session_policy_error,
)
from ..observability.logging import (
    get_logger,
    log_upstream_error,
)
from llm_rosetta_gateway.observability.sanitize import sanitize_upstream_error
from ..transport import (
    ProviderInfo,
    UpstreamConnectionError,
)
from ..transport.token_refresh import force_refresh

if TYPE_CHECKING:
    from ..transport import LaneSaturatedError

logger = get_logger()


def _client_model(body: dict[str, Any], route: ResolvedRoute) -> str:
    """The model the client named, for the error row and the capture record.

    The reader lives in :mod:`proxy.prepare`; the import is local because
    that module imports this one for its refusal responses.
    """
    from .prepare import extract_model

    return extract_model(route.source_provider, body) or ""


async def _upstream_error_passthrough(
    resp_status: int,
    resp_error_text: str,
    resp_raw_content: str | bytes,
    resp_body: Any,
    *,
    body: dict[str, Any],
    target_body: dict[str, Any],
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    persistence: Any | None,
    entry_id: str | None,
    extra_headers: dict[str, str] | None,
    capture_state: CaptureState | None,
    error_phase: str = "upstream",
    is_streaming: bool = False,
    tool_name_collisions: dict[str, int] | None = None,
    tool_name_map: ToolNameMap | None = None,
) -> Response:
    """Log, dump, capture, and return a sanitized upstream error response.

    Args:
        tool_name_collisions: Conflicting tool names from the request leg, when
            the client's own tool list is a plausible cause of the rejection.
            Recorded in the error dump, and appended to the client's error
            message on a request-body rejection (see
            :data:`BODY_REJECTION_STATUSES`) — not on an auth, not-found or
            rate-limit status, where the collision is incidental.
        tool_name_map: The request leg's client↔upstream tool-name pairing.
            When the upstream's rejection names a tool — by an index into the
            list it received, or by a renamed spelling — this is what turns
            that reference back into the client's own declaration, so the
            message the client reads points at a tool it can find.  ``None``
            leaves such messages as the upstream wrote them.
    """
    log_upstream_error(
        resp_status,
        resp_error_text,
        endpoint=str(route.target_provider),
        is_streaming=is_streaming,
    )
    await dump_error(
        persistence,
        request_body=body,
        response_text=resp_error_text,
        converted_body=target_body,
        model=_client_model(body, route),
        source_provider=route.source_provider,
        target_provider=route.target_provider,
        provider_name=route.provider_name,
        status_code=resp_status,
        error_phase=error_phase,
        upstream_url=str(provider_info.base_url),
        request_log_id=entry_id,
        tool_name_collisions=tool_name_collisions,
    )
    if capture_state is not None:
        capture_state.record(
            CapturedRequest(
                original_request=body,
                converted_body=target_body,
                upstream_response=resp_body,
                request_id=(
                    extra_headers.get("x-request-id", "") if extra_headers else ""
                ),
                model=_client_model(body, route),
                source_provider=route.source_provider,
                target_provider=route.target_provider,
                is_stream=False,
                status_code=resp_status,
            )
        )
    return Response(
        body=annotate_tool_errors(
            sanitize_upstream_error(resp_raw_content),
            tool_name_collisions if resp_status in BODY_REJECTION_STATUSES else None,
            hint_for=_tool_schema_hint(
                route,
                body,
                target_body,
                tool_name_map,
                status=resp_status,
            ),
        ),
        status_code=resp_status,
        content_type="application/json",
    )


def _tool_schema_hint(
    route: ResolvedRoute,
    body: dict[str, Any],
    target_body: dict[str, Any],
    tool_name_map: ToolNameMap | None,
    *,
    status: int,
) -> Callable[[str], str | None] | None:
    """Build the tool-schema attribution for one error, when it can apply.

    The hint is computed from the upstream's message at rewrite time — that is
    where the tool reference lives — so this returns the locator's bound
    method rather than a sentence.  Nothing is read until it is called, and a
    status that is not a body rejection gets no locator at all.

    Args:
        route: The route the request took; supplies both dialects.
        body: The client's own request, which holds the declarations the hint
            must name.
        target_body: The converted request the upstream received, which holds
            the positions and names the upstream's message refers to.
        tool_name_map: The client↔upstream name pairing, or ``None`` when no
            conversion ran (a passthrough path with nothing to attribute).
            An empty map on a same-format route is treated the same way: the
            sentence would only restate the path the client already wrote.
        status: The upstream's HTTP status.

    Returns:
        A callable returning the hint for a message, or ``None`` when the
        attribution cannot apply.
    """
    if tool_name_map is None or status not in BODY_REJECTION_STATUSES:
        return None
    # A passthrough route wrote the very body the upstream read, so the
    # sentence would only restate the client's own path back to it.  The hint
    # is worth sending when a conversion or a rename actually happened.
    if not tool_name_map and _same_format(route.source_provider, route.target_provider):
        return None
    return ToolSchemaLocator(
        upstream_format=route.target_provider,
        client_format=route.source_provider,
        upstream_body=target_body,
        client_body=body,
        name_map=tool_name_map,
    ).hint


def _same_format(source: ProviderType, target: ProviderType) -> bool:
    """Whether both ends of a route name one wire format.

    Compared after shim and legacy-name resolution, so ``openai_chat`` and
    ``chat_completions`` — the same body shape under two spellings — count as
    one format.
    """
    return resolve_format(source) == resolve_format(target)


async def _connection_error_response(
    exc: UpstreamConnectionError,
    *,
    body: dict[str, Any],
    target_body: dict[str, Any],
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    persistence: Any | None,
    entry_id: str | None,
    extra_headers: dict[str, str] | None,
    capture_state: CaptureState | None,
    error_phase: str = "upstream",
) -> Response:
    """Build a 502 response for a connection-level upstream failure."""
    await dump_error(
        persistence,
        request_body=body,
        response_text=str(exc),
        converted_body=target_body,
        model=_client_model(body, route),
        source_provider=route.source_provider,
        target_provider=route.target_provider,
        provider_name=route.provider_name,
        status_code=502,
        error_phase=error_phase,
        upstream_url=str(provider_info.base_url),
        request_log_id=entry_id,
    )
    if capture_state is not None:
        capture_state.record(
            CapturedRequest(
                original_request=body,
                converted_body=target_body,
                request_id=(
                    extra_headers.get("x-request-id", "") if extra_headers else ""
                ),
                model=_client_model(body, route),
                source_provider=route.source_provider,
                target_provider=route.target_provider,
                is_stream=False,
                status_code=502,
                upstream_response={"error": str(exc)},
            )
        )
    return error_response_for_source(
        route.source_provider, 502, f"Upstream request failed: {exc}"
    )


async def _first_token_timeout_response(
    *,
    body: dict[str, Any],
    target_body: dict[str, Any],
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    persistence: Any | None,
    entry_id: str | None,
    capture_state: CaptureState | None,
    budget_ms: int,
) -> Response:
    """Build the 504 for a lane that accepted the request and then went quiet.

    Nothing has been written to the client when this is called, so the answer
    can still be an honest status rather than a stream that fails to start.

    Args:
        body: The client's request, for the dump and the capture record.
        target_body: The converted request that was sent upstream.
        route: The route whose provider timed out.
        provider_info: The provider that was waiting.
        persistence: The error-dump store, when one exists.
        entry_id: The request-log row this request owns.
        capture_state: Content capture, when it is on.
        budget_ms: The model's first-token budget, for the message.

    Returns:
        A 504 in the client's own error envelope.
    """
    message = (
        f"Upstream '{route.provider_name}' sent no first token within {budget_ms} ms"
    )
    await dump_error(
        persistence,
        request_body=body,
        response_text=message,
        converted_body=target_body,
        model=_client_model(body, route),
        source_provider=route.source_provider,
        target_provider=route.target_provider,
        provider_name=route.provider_name,
        status_code=504,
        error_phase="stream_first_token",
        upstream_url=str(provider_info.base_url),
        request_log_id=entry_id,
    )
    if capture_state is not None:
        capture_state.record(
            CapturedRequest(
                original_request=body,
                converted_body=target_body,
                request_id="",
                model=_client_model(body, route),
                source_provider=route.source_provider,
                target_provider=route.target_provider,
                is_stream=True,
                status_code=504,
                upstream_response={"error": message},
            )
        )
    return error_response_for_source(route.source_provider, 504, message)


async def _handle_401(
    provider_info: ProviderInfo,
    status_code: int,
    error_text: str,
    source_provider: ProviderType,
) -> tuple[bool, Response | None]:
    """Classify an upstream error and decide whether to retry.

    Returns ``(should_retry, error_response)``:
    - ``(True, None)`` — token refreshed successfully, caller should retry.
    - ``(False, Response)`` — session-policy error, return this to client.
    - ``(False, None)`` — not a 401, the provider mints no credential, or the
      refresh failed.
    """
    # A group channel holds no minting declaration of its own; the credential
    # owner does.  Renew the owner's credential and retry on this channel: the
    # key ring is shared, so the refreshed credential is already here.  The
    # owner can itself be a link (a typed face points at its group entry,
    # which points at the channel that signs in), so walk the chain.
    minting = provider_info.minting_owner()
    if status_code != 401 or not minting.mints_credential:
        return False, None
    kind = classify_auth_error(status_code, error_text)
    if kind == AuthErrorKind.SESSION_POLICY_401:
        logger.warning(
            "ALCF session policy 401 for '%s' — user must re-login",
            provider_info.name,
        )
        return False, error_response_for_source(
            source_provider, 401, rewrite_session_policy_error()
        )
    if await force_refresh(minting):
        logger.info(
            "Retrying request after reactive token refresh for '%s'",
            provider_info.name,
        )
        return True, None
    return False, None


class QuotaRefusal(str, Enum):
    """What an in-band quota refusal leaves the retry budget.

    ``RETRY`` means this provider still has a usable credential, so the same
    upstream may be tried again.  ``EXHAUSTED`` means it has none, and nothing
    this provider does for the rest of the request can succeed.
    """

    RETRY = "retry"
    EXHAUSTED = "exhausted"


# The status-to-class table is ``error_codes.classes``.  What a class means
# for *this* request — whether a retry has budget, whether the key is worth
# demoting, which route may still serve — is decided below, because it reads
# quota, routing and the request, which the foundation cannot import.


@dataclass(frozen=True)
class UpstreamRefusal:
    """A refusal no quota probe explained, carrying what to report."""

    status_code: int
    reason: str


def _quota_refusal(
    provider_info: ProviderInfo,
    status_code: int,
    error_text: str,
) -> tuple[QuotaRefusal | None, Any]:
    """Demote the serving credential after a quota refusal and classify it.

    The signal parser belongs to the vendor probe, so a provider that names the
    exhausted window is demoted immediately rather than at the next poll.  A
    same-provider retry is only worth it when the ring holds another usable
    credential; the already-demoted key is skipped by :meth:`KeyRing.next`.

    Returns:
        ``(refusal, signal)`` — ``(None, None)`` when the error was not a
        quota refusal this gateway can classify, otherwise what the refusal
        leaves this provider able to do, and the signal to explain it.
    """
    from ..quota.service import has_usable_alternative, note_upstream_quota_error

    signal = note_upstream_quota_error(provider_info, status_code, error_text)
    if signal is None:
        return None, None
    if has_usable_alternative(provider_info):
        return QuotaRefusal.RETRY, signal
    return QuotaRefusal.EXHAUSTED, signal


def _count_capacity_refusal(
    provider_info: ProviderInfo,
    status_code: int,
    policy: Any | None = None,
) -> None:
    """Feed one credential-level refusal into the cross-request ladder.

    Used for the statuses the quota probes could not explain (``402``/``429``),
    which are the credential's state.  A capacity refusal is counted per lane
    by :func:`_count_lane_refusal` instead.

    Bookkeeping must not change the answer: this request still gets the
    failover it earned, so a failure here is logged and swallowed.
    """
    from ..quota.service import note_transient_refusal

    try:
        note_transient_refusal(provider_info, status_code, policy)
    except Exception:  # noqa: BLE001 - the refusal path always wins
        logger.warning("Could not record the transient refusal", exc_info=True)


def _count_lane_refusal(
    provider_info: ProviderInfo,
    status_code: int,
    policy: Any | None,
    lane: str,
) -> None:
    """Feed one capacity refusal into the lane's cross-request ladder.

    Args:
        provider_info: The provider that refused.
        status_code: The upstream status.
        policy: The rate-limit rule in force, or ``None`` for the default.
        lane: The lane's key, as :func:`proxy.failover.attempted_lane` builds
            it.
    """
    from ..quota.service import note_lane_refusal

    try:
        note_lane_refusal(provider_info, status_code, policy, lane=lane)
    except Exception:  # noqa: BLE001 - the refusal path always wins
        logger.warning("Could not record the lane refusal", exc_info=True)


def note_transport_refusal(
    provider_info: ProviderInfo,
    *,
    rate_limit: Any | None,
    lane: str,
) -> None:
    """Count a transport failure against its lane, without offering failover.

    The counting half of :func:`connection_refusal_decision`, for the routes
    that answer the failure themselves: the typed pipelines (embeddings,
    rerank, decisions) and the relayed ``compact`` / ``count_tokens`` routes.
    They have no failover budget of their own, but a host that does not answer
    costs every request the whole timeout, and unrecorded it left the routing
    panel calling that lane available.

    The status counted is ``502`` whatever the caller answers: a transport
    failure receives no upstream status, and a timeout is the same "nothing
    came back" from this ladder's point of view.

    Args:
        provider_info: The provider the request could not reach.
        rate_limit: The rule in force, or ``None`` for the default.
        lane: The lane's key, as :func:`proxy.failover.attempted_lane` builds
            it.
    """
    _count_lane_refusal(provider_info, 502, rate_limit, lane)


def connection_refusal_decision(
    provider_info: ProviderInfo,
    exc: UpstreamConnectionError,
    *,
    rate_limit: Any | None,
    lane: str,
) -> RefusalDecision:
    """Count a transport failure against its lane and offer it to failover.

    A host that does not answer is not "ready but unlucky": every request
    against it pays the whole timeout.  The failure never becomes an upstream
    status — nothing was received — so it used to bypass the refusal path
    entirely: no count, no state change, and a client-visible 502 while the
    routing panel still called the provider available.

    Counting it on the lane's capacity ladder is what makes the panel say so:
    the first failure sinks the lane and ``policy.after`` of them disable it
    for the cooldown.  The scope is ``LANE`` because a connection is made
    against the provider's base URL from one candidate; a sibling that uses
    another host may still answer.

    Args:
        provider_info: The provider the request could not reach.
        exc: The transport failure.
        rate_limit: The rule in force, or ``None`` for the default.
        lane: The lane's key, as :func:`proxy.failover.attempted_lane` builds
            it.

    A timeout is the ambiguous case.  :class:`UpstreamTimeoutError` is a
    connection failure only in the gateway's own terms: the request was
    written, so the upstream may have received it and may still be
    generating.  Retrying it on a sibling can bill the work twice and make
    the client wait twice the timeout, which is why failover stays a
    per-model choice (``failover_on_error``): the operator decides whether a
    served request is worth that.  On the streaming path the header had not
    arrived and no bytes were sent, so the same retry costs nothing there.

    Returns:
        A ``LANE``-scoped ``FAILOVER`` decision.  The caller still answers
        502 when the model has not opted in or has nothing left to try.
    """
    note_transport_refusal(provider_info, rate_limit=rate_limit, lane=lane)
    return RefusalDecision(
        RefusalAction.FAILOVER,
        signal=UpstreamRefusal(502, f"upstream transport: {exc}"),
        scope=RefusalScope.LANE,
    )


class RefusalAction(str, Enum):
    """What a failed upstream attempt means for the request.

    The two handlers send differently — one a JSON request, one an SSE
    stream — but a refusal means the same thing to both, so the decision is
    taken once and each handler acts on it in its own transport.
    """

    #: The attempt failed in a way that answers the client directly.
    RETURN = "return"
    #: The same upstream may be tried again (a refreshed credential, or
    #: another key in the ring).
    RETRY = "retry"
    #: This provider has no usable credential left; another may serve.
    FAILOVER = "failover"
    #: Nothing to retry and nothing to fail over to; the caller reports the
    #: upstream's own refusal.
    BREAK = "break"


class RefusalScope(str, Enum):
    """Whose failure a refusal reports, and so what a failover may reuse.

    The distinction decides how much of a route the retry may still use, so it
    is made here, where the status is classified, rather than in the retry
    path: a credential-level refusal takes the provider's siblings down with
    it, a lane-level one leaves them standing.
    """

    #: One key's state — a ``429``, a ``402``, a spent allowance.  Every lane
    #: of the provider shares the key, so all of them are out for the retry.
    CREDENTIAL = "credential"
    #: The project served by this channel refused; its key may serve another.
    CHANNEL = "channel"
    #: One upstream model's failure — a transient status, a first token that
    #: never came.  The provider's other lanes may still serve.
    LANE = "lane"


@dataclass(frozen=True)
class RefusalDecision:
    """The outcome of :func:`decide_on_refusal`."""

    action: RefusalAction
    #: The answer to return, when ``action`` is ``RETURN``.
    response: Response | None = None
    #: The quota signal that explains a ``FAILOVER``.
    signal: Any = None
    #: What the refusal was about, when ``action`` is ``FAILOVER``.
    scope: RefusalScope | None = None


async def decide_on_refusal(
    provider_info: ProviderInfo,
    status_code: int,
    error_text: str,
    source_provider: ProviderType,
    *,
    rate_limit: Any | None = None,
    lane: str,
    error_class_rules: tuple[ErrorClassRule, ...] = (),
) -> RefusalDecision:
    """Classify a failed upstream attempt into one action.

    The order matters: a ``401`` that a credential refresh can fix is a retry,
    not a refusal, and a session-policy ``401`` answers the client before
    either is considered.  A transient status never reaches the quota probe:
    it says the provider could not serve, not that the key is spent.

    A ``429`` is counted against the lane first — every lane, whatever its
    quota declaration — so a provider that no probe can read still sinks and
    finally disables instead of being retried as if nothing happened.  A
    capacity status is counted the same way, against the provider itself,
    before the request fails over: the first refusal sinks it and a run of
    them takes it out of rotation for later requests.

    Args:
        provider_info: The provider that just refused.
        status_code: The upstream's HTTP status.
        error_text: The upstream's error body, as text.
        source_provider: The client's dialect, for a direct answer.
        rate_limit: The continuous-429 rule in force, or ``None`` for the
            default.
        lane: The key of the lane this attempt was made on, as
            :func:`proxy.failover.attempted_lane` builds it.  A capacity
            refusal is counted against this lane, not the provider
            (``#1452``); the credential-level counting stays provider-wide.
        error_class_rules: The shim's ``403`` rules.  A ``credential`` match
            joins the refusal walk (demote, exclude, re-resolve); a
            ``request`` match or an unknown body keeps the passthrough.

    Returns:
        The action to take, with the response for ``RETURN`` and the signal
        for ``FAILOVER``.
    """
    if status_code == 429:
        from ..quota.service import note_upstream_rate_limit

        note_upstream_rate_limit(provider_info, rate_limit)

    retry, err = await _handle_401(
        provider_info, status_code, error_text, source_provider
    )
    if err is not None:
        return RefusalDecision(RefusalAction.RETURN, response=err)
    if retry:
        return RefusalDecision(RefusalAction.RETRY)
    rule = status_rule(status_code)
    if rule.error_class is ErrorClass.TRANSIENT:
        if rule.capacity:
            _count_lane_refusal(provider_info, status_code, rate_limit, lane)
        return RefusalDecision(
            RefusalAction.FAILOVER,
            signal=UpstreamRefusal(status_code, f"upstream {status_code}"),
            scope=RefusalScope.LANE,
        )
    matched = match_error_class(status_code, error_text, error_class_rules)
    if (
        matched is not None
        and matched.error_class == ErrorClass.CREDENTIAL
        and is_project_denial(error_text)
    ):
        # Project IAM is not a quota signal. Do not demote the shared key.
        return RefusalDecision(
            RefusalAction.FAILOVER,
            signal=UpstreamRefusal(status_code, "upstream project denied"),
            scope=RefusalScope.CHANNEL,
        )
    refusal, signal = _quota_refusal(provider_info, status_code, error_text)
    if refusal is None and status_code == 429:
        # No probe could classify it, but the status is unambiguous: this lane
        # is rate limited.  The refusals were counted above, so the provider
        # sinks — or is disabled — for the next request; for this one it has
        # nothing left to give, and another provider may serve.
        from llm_rosetta.contracts.quota import InBandSignal

        refusal = QuotaRefusal.EXHAUSTED
        signal = InBandSignal(cooldown_seconds=None, reason="upstream answered 429")
    if refusal is QuotaRefusal.RETRY:
        return RefusalDecision(RefusalAction.RETRY)
    if refusal is QuotaRefusal.EXHAUSTED:
        return RefusalDecision(
            RefusalAction.FAILOVER, signal=signal, scope=RefusalScope.CREDENTIAL
        )
    if rule.error_class is ErrorClass.CREDENTIAL:
        # No probe explained it, but the status alone is a refusal: count it
        # toward the same ladder, so a provider that keeps answering 429 or
        # 402 is taken out of rotation after a few attempts.
        _count_capacity_refusal(provider_info, status_code, rate_limit)
        return RefusalDecision(
            RefusalAction.FAILOVER,
            signal=UpstreamRefusal(status_code, f"upstream {status_code}"),
            scope=RefusalScope.CREDENTIAL,
        )
    if matched is not None and matched.error_class == ErrorClass.CREDENTIAL:
        # The body says the serving account cannot answer, whatever the
        # request was: the same demote-and-reselect walk as 402/429.
        _count_capacity_refusal(provider_info, status_code, rate_limit)
        return RefusalDecision(
            RefusalAction.FAILOVER,
            signal=UpstreamRefusal(
                status_code,
                f"upstream {status_code}: {matched.error_class} rule "
                f"{matched.pattern!r}",
            ),
            scope=RefusalScope.CREDENTIAL,
        )
    # A request-class rule and an unknown body both keep the upstream's
    # answer byte for byte: another account would hit the same refusal.
    return RefusalDecision(RefusalAction.BREAK)


def inference_error_response(
    route: ResolvedRoute, body: Any, retry_after: str | None = None
) -> Response | None:
    """Check the raw body and render only a safe diagnosis and retry delay."""
    if route.inference_error is None or not isinstance(body, dict):
        return None
    error = route.inference_error(body)
    if error is None:
        return None
    fields: dict[str, str] = {}
    if error.status == 429:
        fields = {
            "error_code": "rate_limit_exceeded",
            "error_type": "rate_limit_error",
            "google_status": "RESOURCE_EXHAUSTED",
        }
    response = error_response_for_source(
        route.source_provider, error.status, error.message, **fields
    )
    if error.retry_after is not None:
        response.headers["Retry-After"] = str(error.retry_after)
    elif isinstance(retry_after, str) and retry_after.isascii():
        if retry_after.isdecimal():
            response.headers["Retry-After"] = retry_after
        else:
            try:
                date = parsedate_to_datetime(retry_after)
                if date.tzinfo is not None:
                    response.headers["Retry-After"] = format_datetime(
                        date.astimezone(timezone.utc), usegmt=True
                    )
            except (ValueError, OverflowError):
                pass
    return response


def inference_attempt_result(
    route: ResolvedRoute,
    upstream: Any,
    body: Any,
    *,
    stream_error_text: str | None = None,
) -> tuple[int, str, Response | None]:
    """Resolve the status and safe refusal before recording an attempt as served.

    A transport-level error already has a status. A successful transport may
    carry a structured refusal instead; keep its client envelope through the
    retry decision so the status, body and Retry-After all come from one attempt.
    """
    if upstream.is_error:
        text = upstream.error_text if stream_error_text is None else stream_error_text
        return upstream.status_code, text, None
    response = inference_error_response(
        route, body, getattr(upstream, "retry_after", None)
    )
    if response is not None:
        return response.status_code, response.body.decode(), response
    return upstream.status_code, "", None


async def _soft_error_response(
    route: ResolvedRoute,
    resp_body: Any,
    body: dict[str, Any],
    target_body: dict[str, Any],
    *,
    provider_info: Any,
    persistence: Any | None,
    entry_id: str | None,
    extra_headers: dict[str, str] | None = None,
    capture_state: Any | None = None,
    tool_name_collisions: dict[str, int] | None = None,
    tool_name_map: ToolNameMap | None = None,
) -> Response | None:
    """Return an error response if *resp_body* matches a soft-error pattern."""
    matched = _check_soft_errors(route.soft_error_patterns, resp_body)
    if matched is None:
        return None
    logger.warning("Soft-error detected in upstream 200 response: %s", matched.pattern)
    return await _upstream_error_passthrough(
        matched.status_code,
        matched.message,
        json.dumps(resp_body).encode() if resp_body else b"",
        resp_body,
        body=body,
        target_body=target_body,
        route=route,
        provider_info=provider_info,
        persistence=persistence,
        entry_id=entry_id,
        extra_headers=extra_headers,
        capture_state=capture_state,
        error_phase="soft_error",
        tool_name_collisions=tool_name_collisions,
        tool_name_map=tool_name_map,
    )


async def _detect_stream_chunk_error(
    chunk: dict[str, Any],
    *,
    soft_error_patterns: tuple[SoftErrorPattern, ...],
    stream_status: int,
    model: str,
    dump_ctx: DumpContext | None,
    entry_id: str | None,
) -> UpstreamStreamError | None:
    """Check a stream chunk for soft-errors and upstream error events.

    Returns the classified error if there is one, ``None`` otherwise.  The
    classification keeps the upstream's code and request id, which the
    terminal event needs: a generic message makes a plan-usage failure
    indistinguishable from a transient one.
    """
    soft_match = _check_soft_errors(soft_error_patterns, chunk)
    if soft_match:
        logger.warning("Soft-error detected in stream chunk: %s", soft_match.pattern)
        stream_error = UpstreamStreamError(
            message=soft_match.message, status=soft_match.status_code
        )
        error_phase = "soft_error"
    else:
        classified = classify_upstream_error(chunk)
        if classified is None:
            return None
        stream_error = UpstreamStreamError(
            message=classified.message,
            code=classified.code,
            request_id=classified.request_id,
            status=stream_status,
        )
        error_phase = "stream_chunk"
        log_upstream_error(
            stream_status,
            json.dumps(chunk)[:2000],
            endpoint=model,
            is_streaming=True,
        )

    error_status = stream_error.status or stream_status

    _dc = dump_ctx or DumpContext()
    await dump_error(
        _dc.persistence,
        request_body=_dc.request_body,
        response_text=json.dumps(chunk)[:2000],
        converted_body=_dc.converted_body,
        model=model,
        source_provider=_dc.source_provider,
        target_provider=_dc.target_provider,
        provider_name=_dc.provider_name,
        status_code=error_status,
        error_phase=error_phase,
        upstream_url=_dc.upstream_url,
        request_log_id=entry_id,
        tool_name_collisions=_dc.tool_name_collisions,
    )
    return stream_error


@dataclass
class DumpContext:
    """Bundles error-dump parameters passed through streaming pipelines."""

    persistence: Any | None = None
    request_body: dict | None = None
    converted_body: dict | None = None
    source_provider: str | None = None
    target_provider: str | None = None
    provider_name: str | None = None
    upstream_url: str | None = None
    tool_name_collisions: dict[str, int] | None = None


def error_response_for_source(
    source_provider: ProviderType,
    status_code: int,
    message: str,
    *,
    error_type: str | None = None,
    error_code: str | None = None,
    google_status: str | None = None,
) -> Response:
    """Return an error response formatted for the source provider's envelope.

    The type follows the same split the streaming envelope uses, so a client
    gets one verdict whether it asked with ``stream: true`` or not:

    - ``>= 502``: the upstream produced something this gateway could not turn
      into a reply — ``api_error`` (Google: ``UNAVAILABLE``).  The client's
      request was fine, so it must not be told to go fix it.
    - ``500–501``: the gateway itself broke or cannot serve this target
      format — ``server_error`` (Google: ``INTERNAL``), the word both vendors
      use for their own fault.
    - ``4xx``: ``invalid_request_error`` (Google: ``INVALID_ARGUMENT``).

    Args:
        source_provider: The client's format, which picks the envelope.
        status_code: HTTP status code.
        message: Human-readable message.
        error_type: Override for the OpenAI / Anthropic ``type`` field.
        error_code: OpenAI-specific ``code`` field (e.g. ``model_not_found``);
            ignored by the Anthropic and Google envelopes.
        google_status: Override for the Google ``status`` field.

    Returns:
        The formatted error response.
    """
    api_format = detect_api_format_from_provider(source_provider)
    terminal = classify_status(status_code)
    if error_type is None:
        # OpenAI distinguishes its own fault from the upstream's; Anthropic
        # has no `server_error` at all — every 5xx is `api_error`, "an
        # unexpected error has occurred internal to Anthropic's systems" —
        # so Messages keeps that word at 500 too.  The table owns the words.
        error_type = (
            terminal.openai_type if api_format == "openai" else terminal.anthropic_type
        )
    if google_status is None:
        google_status = terminal.google_status
    return format_error_response(
        api_format,
        status_code,
        message,
        error_type=error_type,
        error_code=error_code,
        google_status=google_status,
    )


def model_not_found_fields(source_provider: ProviderType) -> dict[str, str]:
    """The builder arguments a 404 "no such model" carries, per dialect.

    One condition, three spellings: OpenAI's formats carry
    ``type: invalid_request_error`` with ``code: model_not_found``; Anthropic
    has no ``code`` and types it ``not_found_error``; Google's envelope has
    neither and puts the word in ``status: NOT_FOUND``.  The chat route and the
    typed flow both refuse an unknown model, so the table is written once.

    Args:
        source_provider: The client's format, which picks the dialect.

    Returns:
        Keyword arguments for :func:`error_response_for_source`; ``error_type``
        is always present.
    """
    api_format = detect_api_format_from_provider(source_provider)
    return {
        "error_type": (
            "not_found_error" if api_format == "anthropic" else "invalid_request_error"
        ),
        "error_code": "model_not_found",
        "google_status": "NOT_FOUND",
    }


def local_capacity_response(
    source_provider: ProviderType,
    exc: LaneSaturatedError,
) -> Response:
    """The 503 a locally saturated lane returns, with ``Retry-After``.

    A process lane whose slots and bounded queue are full refuses before any
    bytes reach the vendor.  That is a local capacity condition, not an
    upstream refusal, so the body is a 503 in the client's own envelope and
    the header tells it when to retry.  The caller records
    ``local_capacity`` in the request profile; nothing feeds the upstream
    quota/breaker/capacity ladders.
    """
    from ..transport import LaneSaturatedError

    assert isinstance(exc, LaneSaturatedError)
    response = error_response_for_source(
        source_provider,
        503,
        str(exc),
        error_code=exc.reason,
    )
    response.headers["Retry-After"] = exc.retry_after_header()
    response.headers["x-rosetta-local-capacity"] = exc.reason
    return response


def note_local_capacity_refusal(
    ctx: Any,
    request: Any,
    exc: LaneSaturatedError,
) -> None:
    """Record a local-capacity refusal on the lifecycle, once.

    A process lane that refuses before any upstream send leaves two facts:
    the request has no upstream outcome, and the capacity counter is the
    refusal's ledger.  Doing both here keeps the handlers' branch count low
    and the accounting identical on every route.

    Args:
        ctx: The current lifecycle context, when one is active.
        request: The request, for its app's metrics collector.
        exc: The lane's saturation error.
    """
    if ctx is None:
        return
    metrics = getattr(getattr(request, "app", None), "metrics", None)
    ctx.note_local_capacity(exc.as_profile(), metrics)
