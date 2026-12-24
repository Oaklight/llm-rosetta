"""The per-request selection state, and who the request is.

Selection happens at two points in a request's life that a pipeline sits
between: the provider is chosen *before* the request body has been converted,
and the upstream credential and session identity *after* it has been, because
the latter are keyed on the converted request.  The two cannot be one call, so
they share this object instead — created at the edge of the gateway, filled by
the stages as the request advances, and read by the transport.

Nothing here survives the request.  In particular the layer reads no history:
every value below is derived from the request in hand, which is what lets the
gateway run without a store.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .session_identity import SessionIdentity

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..transport.provider_info import KeyRing, ProviderInfo
    from .eligibility import Eligibility
    from .strategy import EntryKey, ModelRoute, ProviderEntry


@dataclass(frozen=True, slots=True)
class Identity:
    """Who a request is, as far as selection is concerned.

    Filled in two steps, because the two halves become knowable at different
    times: the client is known once the request has been authenticated, the
    conversation only once the request's body has been read.

    Attributes:
        client: SHA-256 of the client's gateway API key, or ``None`` when the
            request carried no key at all (a keyless deployment, or auth
            switched off).  Stable for the life of that credential.
        session: The conversation the request belongs to, with the source it
            was read from.  See :mod:`~llm_rosetta_gateway.routing.session_identity`:
            a value the client declared is safe to key state on, a derived one
            is not.
    """

    client: str | None = None
    session: SessionIdentity = SessionIdentity()

    @property
    def conversation(self) -> str | None:
        """The conversation id, whatever produced it.

        The name the request log and the upstream session header already use;
        a consumer that stores state must read ``session.declared`` instead.
        """
        return self.session.value


class SelectionContext:
    """One request's selection state, filled stage by stage.

    Attributes are set through the methods rather than assigned directly, so
    that the order the stages run in is the only way the object changes shape.
    """

    __slots__ = (
        # Fixed inputs, set when the context is created.
        "model",
        "source_format",
        # The config's view of the world, installed by the router.
        "model_route",
        "providers",
        "provider_types",
        "provider_shim_names",
        "provider_account_tokens",
        "model_capabilities",
        # Filled by the stages.
        "identity",
        "eligibility",
        "rule_facts",
        "required_capabilities",
        "chosen",
        "provider_info",
        "ir_request",
        "quota_headroom",
        "quota_excluded",
        "failover_excluded",
        "refused_credentials",
        "lane_excluded",
        "pinned",
        "pinned_lane",
        "capability_probe",
        "key_affinity",
        "upstream_session_id",
        "headers",
        "source_body",
        "preread",
    )

    def __init__(self, model: str, source_format: str) -> None:
        """Create the context for one request.

        Args:
            model: The model name the client asked for.
            source_format: The API standard the request arrived in.
        """
        self.model = model
        self.source_format = str(source_format)

        self.model_route: ModelRoute | None = None
        self.providers: Mapping[str, ProviderInfo] = {}
        self.provider_types: Mapping[str, str] = {}
        self.provider_shim_names: Mapping[str, str | None] = {}
        self.provider_account_tokens: Mapping[str, str] = {}
        # The config's declared capabilities, keyed by model, with no default
        # applied: a key that is absent means nobody declared capabilities for
        # that model (the operator wrote none, and its shim declares no
        # ``default_capabilities``).  Absent is "no information", which is
        # deliberately *not* the same as the generic ``["text"]`` fallback the
        # proxy's route resolution applies — routing must not narrow a request
        # on a default nobody asked for (#1908).
        self.model_capabilities: Mapping[str, list[str]] = {}

        self.identity = Identity()
        # The one eligibility predicate's answer for every candidate, keyed by
        # the candidate's key — (provider, upstream model) — because two lanes
        # of one provider are distinct candidates.  Computed once by the stage
        # that runs first; nothing after it re-derives whether a lane may
        # serve.
        self.eligibility: Mapping[EntryKey, Eligibility] = {}
        # What a rule sees: the source request in IR form, reduced to the
        # facts rules read.  Built by the caller only when the model has
        # rules, so a model without them pays nothing for the feature.
        self.rule_facts: Any = None
        # Capabilities the request needs from whichever provider serves it
        # (vision for an image, tools for a tool-using request, reasoning for
        # an effort-bearing one).  Empty when nothing asked or the route has
        # no per-entry capabilities to compare against.
        self.required_capabilities: frozenset[str] = frozenset()
        self.chosen: ProviderEntry | None = None
        self.provider_info: ProviderInfo | None = None

        self.ir_request: dict[str, Any] | None = None
        # Smallest remaining share per candidate, 0..1; absent means "not
        # measured", which is deliberately not the same as "spent".
        self.quota_headroom: Mapping[EntryKey, float] = {}
        # Providers whose every fresh reading says the allowance is spent.
        # Distinct from a provider block: this is a reading, not a decision.
        self.quota_excluded: frozenset[str] = frozenset()
        # Providers this request has already been refused by.  They are out
        # for the rest of *this* request only — a failed-over request must not
        # bounce back to the provider that just said no.
        # Ring identity keeps independent providers with identical key text separate.
        self.refused_credentials: dict[KeyRing, frozenset[str]] = {}
        self.failover_excluded: frozenset[str] = frozenset()
        # Candidate lanes this request has been refused by for a reason of
        # their own — an upstream error, a first token that never came —
        # rather than a credential's.  Keys, not names: the provider's other
        # lanes share the credential and may still serve, so only the lane
        # that answered leaves the route.
        self.lane_excluded: frozenset[EntryKey] = frozenset()
        # One provider this request must be served by, if the caller asked
        # for a specific one.  Every other candidate is excluded, so neither
        # the strategy nor failover can leave the pinned provider.
        self.pinned: str | None = None
        # One lane of that provider, when the pin names an upstream model as
        # well.  Two lanes of one provider share a credential but are distinct
        # candidates, so a provider pin alone cannot answer "this upstream".
        self.pinned_lane: EntryKey | None = None
        # An admin capability probe: the route must carry every capability so
        # the pipeline's strip passes do not remove the very field being
        # tested.  Held here, not on the resolved route, so a failover
        # re-resolution keeps the bypass too.
        self.capability_probe = False
        self.key_affinity = True
        self.upstream_session_id: str | None = None
        # The request as the client sent it, for the conversation identity:
        # headers any casing, and the body before any converter touched it.
        self.headers: Mapping[str, str] = {}
        self.source_body: Mapping[str, Any] | None = None
        #: The request already read into IR for the rules, offered to the pipeline.
        self.preread: Any = None

    # -- the config's view -------------------------------------------------

    def install_route(
        self,
        *,
        model_route: ModelRoute,
        providers: Mapping[str, ProviderInfo],
        provider_types: Mapping[str, str],
        provider_shim_names: Mapping[str, str | None],
        provider_account_tokens: Mapping[str, str],
        model_capabilities: Mapping[str, list[str]] | None = None,
    ) -> None:
        """Hand the context the router's own tables.

        Passed in rather than looked up through a config back-reference: the
        stages then need nothing from the gateway's config object, and a test
        can drive them with plain dictionaries.
        """
        self.model_route = model_route
        self.providers = providers
        self.provider_types = provider_types
        self.provider_shim_names = provider_shim_names
        self.provider_account_tokens = provider_account_tokens
        self.model_capabilities = model_capabilities or {}

    # -- what the stages record -------------------------------------------

    def with_client(self, key_hash: str | None) -> None:
        """Record the authenticated client.

        Args:
            key_hash: The client key's hash, or ``None`` when there was no key.
        """
        self.identity = replace(self.identity, client=key_hash)

    def with_conversation(self, conversation: str | None) -> None:
        """Record a conversation id with no carrier behind it.

        Kept for callers that already hold a derived value; a real request
        goes through :meth:`with_session`, which records the source too.
        """
        self.identity = replace(
            self.identity,
            session=SessionIdentity(conversation, "derived:opening")
            if conversation is not None
            else SessionIdentity(),
        )

    def with_session(self, session: SessionIdentity) -> None:
        """Record the conversation identity of the request.

        Args:
            session: The identity and the carrier that produced it.
        """
        self.identity = replace(self.identity, session=session)

    def with_source_request(
        self,
        headers: Mapping[str, str] | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> None:
        """Hand the context the request as the client sent it.

        The conversation identity is read from these before any conversion:
        a header carrier needs no body, and a body carrier must be read from
        the original bytes, where a per-turn cache mark has not been moved by
        a converter yet.
        """
        if headers is not None:
            self.headers = dict(headers)
        if body is not None:
            self.source_body = body

    def choose(self, entry: ProviderEntry) -> None:
        """Record the provider this request will be served by."""
        self.chosen = entry

    def with_provider_info(self, provider_info: ProviderInfo) -> None:
        """Record the transport configuration the request will be sent with."""
        self.provider_info = provider_info

    def with_preread(self, preread: Any) -> None:
        """Offer the IR the rules read to the pipeline that converts the request.

        The pipeline adopts it only when it provably equals its own read
        (``PreReadRequest.fits``); a model rewrite or any other change makes
        it read again.
        """
        self.preread = preread

    def with_rule_facts(self, facts: Any) -> None:
        """Record what the model's rules see of this request.

        Set by the edge, before the chain runs: the rules stage is one of the
        stages, and the IR it reads has to exist before any of them starts.
        """
        self.rule_facts = facts

    def with_required_capabilities(self, capabilities: frozenset[str]) -> None:
        """Record what this request needs a provider to be able to do.

        Set by the edge, alongside the rule facts: an image needs vision, a
        tool list needs tools, an effort needs reasoning.  A route whose
        entries declare no capabilities never compares against it.
        """
        self.required_capabilities = frozenset(capabilities)

    def with_eligibility(self, answers: Mapping[EntryKey, Eligibility]) -> None:
        """Record the one predicate's answer for every candidate.

        The stage that fills this runs first, so every later stage reads a
        decision instead of re-deriving one.
        """
        self.eligibility = dict(answers)

    def with_quota_headroom(
        self,
        headroom: Mapping[EntryKey, float],
        excluded: frozenset[str] = frozenset(),
    ) -> None:
        """Record how much allowance each candidate has left, and who has none.

        The excluded set is provider names: a spent allowance is one
        credential's state, and every lane of that provider shares it — the
        same credential-level reading as failover exclusion.
        """
        self.quota_headroom = dict(headroom)
        self.quota_excluded = excluded

    def with_failover_excluded(self, names: frozenset[str] | set[str]) -> None:
        """Record providers this request must not be served by again.

        Names, not candidate keys: a refusal this reacts to is credential-level
        (429, quota), and every lane of a provider shares its credentials, so
        excluding the name excludes all of its lanes.  A refusal that is about
        one upstream model instead — a 5xx from that lane, say — is recorded
        by :meth:`with_lane_excluded`, which leaves the siblings in the route.

        The previous choice is voided along with it: the caller is about to
        re-run selection, and a stage that finds nothing must not leave the
        refused provider standing.
        """
        self.failover_excluded = frozenset(names)
        self.chosen = None
        self.provider_info = None

    def with_lane_excluded(self, keys: frozenset[EntryKey] | set[EntryKey]) -> None:
        """Record lanes this request must not be sent to again.

        The lane-level counterpart of :meth:`with_failover_excluded`: the
        provider keeps its credential as far as this request is concerned, so
        only the candidate keys named here leave the route.  The previous
        choice is voided for the same reason.

        Args:
            keys: The candidate keys — ``(provider, upstream model)`` — that
                refused this request.
        """
        self.lane_excluded = frozenset(keys)
        self.chosen = None
        self.provider_info = None

    def with_pinned_provider(
        self, name: str | None, lane: EntryKey | None = None
    ) -> None:
        """Serve this request from *name* only, or from one lane of it.

        Used by the admin test path to reach one provider of a multi-provider
        model, and by the capability probe to reach one exact lane.  ``None``
        clears the pin and restores ordinary routing; a *name* without a
        *lane* keeps the whole provider's lanes available.
        """
        self.pinned = name or None
        self.pinned_lane = lane if self.pinned is not None else None

    def with_capability_probe(self) -> None:
        """Mark this request as an admin capability probe.

        The resolved route then carries every capability instead of the
        entry's declaration, so the pipeline does not strip the image or
        reasoning field the probe exists to test.  Resolution reads this
        field on every attempt, including a failover re-resolution.
        """
        self.capability_probe = True

    def excluded_providers(self) -> frozenset[EntryKey]:
        """Every candidate selection must skip: ineligible, spent, failed over.

        The answer is candidate keys.  The quota and failover sets are provider
        names — both are credential-level facts — so each name is widened to
        every lane it names.  The lane set is already keyed, so it is added as
        it stands: the provider's other lanes stay in the route.

        A pin excludes every other candidate, so a pinned request cannot be
        served by a provider the caller did not name; pinning a provider keeps
        all of its lanes, while pinning a lane keeps only that one.
        """
        excluded = frozenset(
            answer.key for answer in self.eligibility.values() if not answer.eligible
        )
        by_name = self.quota_excluded | self.failover_excluded
        if by_name:
            excluded |= frozenset(p.key for p in self.candidates if p.name in by_name)
        if self.lane_excluded:
            excluded |= self.lane_excluded
        if self.pinned_lane is not None:
            return frozenset(
                {p.key for p in self.candidates if p.key != self.pinned_lane} | excluded
            )
        if not self.pinned:
            return excluded
        return frozenset(
            {p.key for p in self.candidates if p.name != self.pinned} | excluded
        )

    def with_ir_request(self, ir_request: dict[str, Any]) -> None:
        """Record the converted request, once the pipeline has produced one.

        The stages that run after this read it for the fingerprints they key
        their decisions on; nothing before it can, which is why the two halves
        of selection cannot be one call.
        """
        self.ir_request = ir_request

    def with_key_affinity(self, enabled: bool) -> None:
        """Record whether the selected provider wants its keys pinned per client.

        A provider-level setting, so it is known only once a provider has been
        chosen.
        """
        self.key_affinity = enabled

    def with_upstream_session_id(self, session_id: str | None) -> None:
        """Record the session identity the upstream will be told."""
        self.upstream_session_id = session_id

    def is_eligible(self, provider_name: str) -> bool:
        """Whether any lane of *provider_name* is a candidate for this request."""
        return any(
            answer.eligible
            for answer in self.eligibility.values()
            if answer.name == provider_name
        )

    def lanes_of(self, provider_name: str) -> list[ProviderEntry]:
        """Every candidate naming *provider_name*, in route order."""
        return [p for p in self.candidates if p.name == provider_name]

    def first_eligible_lane(self, provider_name: str) -> ProviderEntry | None:
        """The first lane of *provider_name* this request may be served by.

        "May be served by" is the same question :meth:`excluded_providers`
        answers, not only the eligibility predicate: a lane this request
        already failed over from, one a pin rules out, or one the quota
        reading removed is not a candidate even when the provider itself can
        serve.  A caller that wants only the predicate's answer reads
        ``self.eligibility`` directly.
        """
        excluded = self.excluded_providers()
        for entry in self.lanes_of(provider_name):
            if entry.key in excluded:
                continue
            answer = self.eligibility.get(entry.key)
            if answer is not None and answer.eligible:
                return entry
        return None

    @property
    def candidates(self) -> list[ProviderEntry]:
        """Every provider the model is configured with, in order."""
        return list(self.model_route.providers) if self.model_route else []
