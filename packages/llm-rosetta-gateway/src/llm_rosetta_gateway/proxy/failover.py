"""Failover when the lane serving a request cannot answer.

Three kinds of refusal qualify, and they leave different parts of the route
standing:

- A **credential-level** one — an allowance that ran out (a ``429`` the quota
  probe can explain, or a ``402``) — removes the refusing provider. Other
  providers sharing its ring may serve with an untried eligible key. A keyless
  refusal removes only the provider that answered.
- A **channel-level** one — a project denial — removes the channel that
  answered, without marking its shared credential as refused.
- A **content-level** one — a transient upstream status (``5xx``, ``408``,
  ``529``), or a first token that never came — is about the upstream model that
  answered.  Only that lane leaves, the provider's siblings are tried first,
  and another provider is reached only once none of them is left.

Trying another lane or provider at all is a product decision rather than a
routing one — the second one is a different prompt cache and possibly a
different model build — so it is opt-in per model (``failover_on_error``, or
the older ``failover_on_quota``).  What a content-level refusal may spend is
:class:`FailoverBudget` — one sibling retry, then one cross-provider retry.  A
credential-level refusal removes at least the provider that refused, so the
walk is bounded by the number of providers on the route.

Both handlers use this module the same way: ask :func:`failover_candidates`, and
when it returns a target, run the whole request again against it and record the
outcome with :func:`record_failover`.  The streaming handler reaches this
before it has written anything to the client, which is the only point at which
a different answer can still be given.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

from ..transport.provider_info import NoUntriedCredential
from ..routing.failover import (
    reselect_after_credential_refusal,
    reselect_after_lane_refusal,
    reselect_after_provider_denial,
    reselect_after_unusable_provider,
)

from .lifecycle import current_lifecycle

if TYPE_CHECKING:
    from llm_rosetta.contracts.routing import ResolvedRoute

    from ..config import GatewayConfig
    from ..routing import SelectionContext
    from ..routing.strategy import EntryKey
    from ..transport import ProviderInfo
    from .errors import RefusalDecision


@dataclass(frozen=True)
class FailoverBudget:
    """What this request has already spent on content-level retries.

    A content-level refusal earns two: the sibling lane first, then — only if
    that lane has none left, or its sibling refused in turn — another
    provider.  That bounds a request's *content* retries at two.

    A credential-level refusal is not counted here. Each refusal excludes a
    provider; the walk is bounded by the route rather than by a retry count.  The count
    is why a request with four lanes, two unpaid, used to come back 402 with
    two healthy accounts untouched.
    """

    #: How many retries this request has made.  The bound is on the count, not
    #: on either kind below: a provider with no sibling spends a step that
    #: lands on another provider, and a rule that only looked at
    #: ``lane_retried`` would let that shape walk the whole route, one
    #: provider per refusal.
    retries: int = 0
    #: A same-provider sibling has already been tried.
    lane_retried: bool = False
    #: Another provider has already been tried.
    cross_retried: bool = False
    #: Fresh per-attempt allowance for the first step of an SSE request.
    first_event_ms: int | None = None

    def later_step(self) -> FailoverBudget:
        """Keep the retry count, but do not time later MCP steps as a first event."""
        return replace(self, first_event_ms=None)

    @property
    def spent(self) -> int:
        """How many retries this request has made."""
        return self.retries

    def after(self, route: ResolvedRoute, new_route: ResolvedRoute) -> FailoverBudget:
        """The budget once the retry on *new_route* has been made."""
        same_provider = new_route.provider_name == route.provider_name
        return replace(
            self,
            retries=self.retries + 1,
            lane_retried=self.lane_retried or same_provider,
            cross_retried=self.cross_retried or not same_provider,
        )


#: How many retries a content-level refusal may earn: the sibling lane, then
#: another provider.  Two steps, so a request makes at most three upstream
#: attempts however many providers its route lists.
_CONTENT_RETRIES = 2


def lane_label(provider: str, upstream_model: str | None) -> str:
    """How a lane is named in a log line: ``provider`` or ``provider/upstream``."""
    return f"{provider}/{upstream_model}" if upstream_model else provider


def admit_route(
    config: GatewayConfig,
    selection: SelectionContext,
    target: tuple[ResolvedRoute, ProviderInfo] | None,
) -> tuple[ResolvedRoute, ProviderInfo] | None:
    """Reserve only a selected candidate, excluding all its lanes if denied."""
    ctx = current_lifecycle()
    while ctx is not None and target is not None:
        provider = target[0].provider_name
        if ctx.reserve_attempt(provider):
            break
        if selection.pinned or selection.model not in getattr(
            config, "model_failover", {}
        ):
            return None
        target = reselect_after_provider_denial(
            selection, exclude=provider, resolve=config.resolve
        )
    return target


def failover_candidates(
    config: GatewayConfig | None,
    selection: SelectionContext,
    route: ResolvedRoute,
    body: dict[str, Any],
    *,
    decision: RefusalDecision,
    budget: FailoverBudget,
) -> Iterator[tuple[ResolvedRoute, ProviderInfo, dict[str, Any], FailoverBudget]]:
    """Decide whether this request may be tried on another lane or provider.

    The model must have opted in — a different lane is a different prompt
    cache and possibly a different model build — and the budget must still
    allow the attempt the refusal earns.

    Yields:
        A route, transport config, rewritten body and budget for a retry.
        The caller returns after a send. It asks for another candidate only
        when the previous candidate lost its last eligible key before sending.
    """
    from ..observability.logging import get_logger
    from .errors import RefusalScope

    if config is None:
        return
    if selection.model not in getattr(config, "model_failover", {}):
        return
    if decision.scope is RefusalScope.LANE:
        if budget.spent >= _CONTENT_RETRIES:
            return
        if not budget.lane_retried:
            target = reselect_after_lane_refusal(
                selection, lane=_refused_lane(selection, route), resolve=config.resolve
            )
        elif not budget.cross_retried:
            # The sibling has been tried: only another provider is left.
            target = reselect_after_lane_refusal(
                selection,
                lane=_refused_lane(selection, route),
                resolve=config.resolve,
                try_siblings=False,
            )
        else:
            return
    elif decision.scope is RefusalScope.CHANNEL:
        target = reselect_after_unusable_provider(
            selection, exclude=route.provider_name, resolve=config.resolve
        )
    else:
        # Each credential refusal excludes at least this provider, even when
        # another channel can use the next key. The route bounds the walk.
        target = reselect_after_credential_refusal(
            selection, exclude=route.provider_name, resolve=config.resolve
        )
    while (target := admit_route(config, selection, target)) is not None:
        new_route, new_pinfo = target
        new_pinfo = new_pinfo.without_credentials(
            selection.refused_credentials.get(new_pinfo.key_ring, frozenset())
        )
        reason = getattr(decision.signal, "reason", None) or "upstream refusal"
        get_logger().warning(
            "Upstream failover for model %s: %s -> %s (%s)",
            selection.model,
            lane_label(route.provider_name, route.upstream_model),
            lane_label(new_route.provider_name, new_route.upstream_model),
            reason,
        )
        retry_body = dict(body)
        # The client's model name may have been replaced by the first lane's
        # upstream alias; the next lane gets its own, or the original name.
        retry_body["model"] = new_route.upstream_model or selection.model
        yield new_route, new_pinfo, retry_body, budget.after(route, new_route)
        # Only an unsent candidate resumes this iterator. It cannot take another
        # turn, and its admission cost no send and no retry budget.
        target = reselect_after_unusable_provider(
            selection, exclude=new_route.provider_name, resolve=config.resolve
        )
    if decision.scope is RefusalScope.CREDENTIAL:
        get_logger().warning(
            "No other lane for model %s after %s on %s; returning the upstream refusal",
            selection.model,
            getattr(decision.signal, "reason", None) or "upstream refusal",
            lane_label(route.provider_name, route.upstream_model),
        )


class RoutedModel(Protocol):
    """What the lane key reads from a route: the upstream model it names.

    A chat route and a typed route both carry it; only the chat route has a
    selection.
    """

    @property
    def upstream_model(self) -> str | None: ...


def attempted_lane(
    selection: SelectionContext | None, route: RoutedModel, model: str
) -> str:
    """The lane key this attempt was made on.

    The lane ladders are keyed by the candidate, not by the route: a
    model-level upstream alias is what the request is *sent as*, while the
    candidate key is which lane the selection picked (``#1448``).  Counting a
    refusal against the alias would file it under a lane no candidate has, and
    clearing on success would clear someone else's record.

    A candidate that names no upstream model is keyed by the **model the
    client asked for**, not by ``None``: several models may route through one
    provider without naming an upstream, and a shared key would let the healthy
    model's success clear the failing model's evidence (``#1452`` review).

    Args:
        selection: This request's selection state, or ``None`` when the caller
            has none (failover is off in that case).
        route: The route the attempt used.
        model: The model the client asked for, used when the candidate names no
            upstream model.

    Returns:
        The lane key: the candidate's upstream model, or *model*.
    """
    if selection is not None and selection.chosen is not None:
        return selection.chosen.key[1] or model
    return route.upstream_model or model


def _refused_lane(selection: SelectionContext, route: ResolvedRoute) -> EntryKey:
    """The candidate key the attempt was made on.

    The selection's own entry is authoritative: a model-level upstream alias
    can make ``route.upstream_model`` name something the entry key does not,
    and excluding the wrong key would leave the refused lane in the route.
    """
    if selection.chosen is not None:
        return selection.chosen.key
    return (route.provider_name, route.upstream_model)


@contextmanager
def failover_attempt(
    profile: dict[str, Any],
    route: ResolvedRoute,
    new_route: ResolvedRoute,
    decision: RefusalDecision,
) -> Iterator[dict[str, Any]]:
    """Attribute a sent retry to its provider, even when its handler raises."""
    details: dict[str, Any] = {}
    sent = True
    try:
        yield details
    except NoUntriedCredential:
        # The ring changed during preparation. No request was sent; keep the
        # first provider's error and leave the retry's breaker untouched.
        sent = False
        ctx = current_lifecycle()
        if ctx is not None:
            ctx.cancel_unsent_attempt()
    finally:
        # An ordinary exception is still an outcome of the retry, not of the
        # original provider. Only the unsent-credential case has no outcome.
        if sent:
            record_failover(
                profile,
                route=route,
                new_route=new_route,
                decision=decision,
                sub_profile=details,
            )


def record_failover(
    profile: dict[str, Any],
    *,
    route: ResolvedRoute,
    new_route: ResolvedRoute,
    decision: RefusalDecision,
    sub_profile: dict[str, Any],
) -> None:
    """Write the failover into the profile, and point the log at the server.

    The profile entry is what the request log carries, so a reader can see
    that the answer came from the second lane and what kind of refusal moved
    it; the lifecycle row must name the lane whose response the client
    actually received.
    """
    from ..observability.logging import get_logger

    try:
        scope = getattr(decision.scope, "value", None)
        profile["failover"] = {
            "from": route.provider_name,
            "to": new_route.provider_name,
            "from_lane": route.upstream_model,
            "to_lane": new_route.upstream_model,
            "scope": scope,
            "reason": getattr(decision.signal, "reason", None) or "upstream refusal",
            "profile": sub_profile,
        }
        ctx = current_lifecycle()
        # The outermost call runs last, so an attempt that failed over again
        # has already named the lane that served: a second hop's row must not
        # be overwritten with the intermediate one.
        if ctx is not None and "failover" not in sub_profile:
            ctx.note_route(
                target_format=new_route.target_provider,
                provider_name=new_route.provider_name,
                upstream_model=new_route.upstream_model,
            )
    except Exception:  # noqa: BLE001 - bookkeeping must not mask the outcome
        # This runs from a ``finally`` on the failure path, where an exception
        # here would replace the client's error with a bookkeeping one.  The
        # answer always wins; the record is best-effort.
        get_logger().warning("Could not record the failover", exc_info=True)
