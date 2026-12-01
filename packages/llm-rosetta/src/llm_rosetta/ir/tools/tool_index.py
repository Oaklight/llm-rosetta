"""Search the request's own tools: a BM25F index over IR tool definitions.

Decision record: #394 (2026-12-01).  When an upstream cannot render a client
dialect's tool-search construct, the gateway declares one synthetic search tool
and runs the model's search call here, over the session's corpus: the tools the
client declared (deferred ones included), the tools of resolved MCP servers, and
the intrinsic kinds the upstream can execute.  The ranking is the vendored
:mod:`llm_rosetta._vendor.sparse_search` component (BM25F multi-field), never a
hand-written scorer.

The index is over IR values only, so it does not know which dialect a tool came
from.  Field weights and the relative score floor follow the same rules the
search component is used with elsewhere: the name weighs most, then the
description and the search hint, then the group and tags, then the parameter
names.

Two refinements the component does not provide are added here:

* an exact tool-name query returns that tool first, without a fuzzy score;
* CJK runs are indexed as overlapping bigrams, so a Chinese query can match a
  Chinese description (the component's default tokenizer splits on whitespace
  and would treat a whole run as one token).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..._vendor.sparse_search import SparseIndex
from ..model import ToolDefinition

#: BM25F field boosts.  Name first, then the two text fields that describe what
#: the tool is for, then identity (group/tags), then the call signature.
DEFAULT_FIELD_WEIGHTS: dict[str, float] = {
    "name": 3.0,
    "description": 2.0,
    "search_hint": 2.0,
    "tags": 1.5,
    "params": 1.0,
}

#: A hit is kept when its score is at least this fraction of the best score.
DEFAULT_MIN_RELATIVE_SCORE = 0.3

#: How many ranked candidates are fetched before the relative floor is applied,
#: as a multiple of ``top_k``.  The component has no floor of its own, and a
#: cut list can leave fewer than ``top_k`` hits above the floor.
_CANDIDATE_FACTOR = 4

_CJK = re.compile(r"[㐀-䶿一-鿿぀-ヿ가-힯]+")
_WORD = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Tokenize one indexed field, splitting CJK runs into bigrams.

    Args:
        text: The field text.

    Returns:
        Lower-cased latin/number words, the parts of snake_case and camelCase
        identifiers, and overlapping two-character tokens for every CJK run.
    """
    tokens: list[str] = []
    lowered = text.lower()
    tokens.extend(_WORD.findall(lowered))
    for word in _WORD.findall(text):
        tokens.extend(_split_identifier(word))
    for run in _CJK.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        tokens.append(run)
    return tokens


def _split_identifier(word: str) -> list[str]:
    """Split ``get_customer`` / ``getCustomer`` into searchable parts."""
    snake = [part for part in word.split("_") if part]
    camel = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", word)
    parts = [part.lower() for part in snake + camel]
    return [part for part in parts if len(part) > 1]


@dataclass(frozen=True)
class ToolSearchHit:
    """One tool the index ranked, and the score it got."""

    tool: ToolDefinition
    score: float


def _doc_id(tool: ToolDefinition) -> str:
    """The index key: the tool's identity is ``(name, group)``."""
    group = tool.get("tool_group") or ""
    return f"{group}\x1f{tool.get('name', '')}"


def _param_names(schema: Any, *, limit: int = 60) -> str:
    """Names (and one nested level) of a JSON Schema's properties."""
    if not isinstance(schema, Mapping):
        return ""
    names: list[str] = []

    def walk(properties: Any) -> None:
        if not isinstance(properties, Mapping):
            return
        for name, spec in properties.items():
            if len(names) >= limit:
                return
            names.append(str(name))
            if isinstance(spec, Mapping):
                walk(spec.get("properties"))

    walk(schema.get("properties"))
    return " ".join(names)


def _tags(tool: ToolDefinition) -> str:
    """The group name, plus any declared tags, as one field."""
    parts: list[str] = []
    group = tool.get("tool_group")
    if isinstance(group, str) and group:
        parts.append(group)
    metadata = tool.get("metadata")
    if isinstance(metadata, Mapping):
        tags = metadata.get("tags")
        if isinstance(tags, str):
            parts.append(tags)
        elif isinstance(tags, Iterable) and not isinstance(tags, (str, bytes)):
            parts.extend(str(tag) for tag in tags)
    return " ".join(parts)


def _search_hint(tool: ToolDefinition) -> str:
    metadata = tool.get("metadata")
    if isinstance(metadata, Mapping):
        hint = metadata.get("search_hint")
        if isinstance(hint, str):
            return hint
    return ""


class ToolSearchIndex:
    """A BM25F index over a request's IR tool definitions.

    The index is built once per request (the corpus is per session) and queried
    for every search call the model makes.  Tools without a name are skipped;
    the caller decides which tools belong to the corpus.

    Args:
        tools: The corpus, as IR tool definitions.
        field_weights: Per-field boosts; defaults to
            :data:`DEFAULT_FIELD_WEIGHTS`.
        top_k: The most hits one search returns, unless the caller passes one.
        min_relative_score: The floor, as a fraction of the best hit's score.
    """

    def __init__(
        self,
        tools: Sequence[ToolDefinition],
        *,
        field_weights: Mapping[str, float] | None = None,
        top_k: int = 10,
        min_relative_score: float = DEFAULT_MIN_RELATIVE_SCORE,
    ) -> None:
        self.top_k = max(1, top_k)
        self.min_relative_score = min_relative_score
        self._tools: dict[str, ToolDefinition] = {}
        self._exact: dict[str, str] = {}
        self._index = SparseIndex(
            field_weights=dict(field_weights or DEFAULT_FIELD_WEIGHTS),
            tokenize=tokenize,
        )
        for tool in tools:
            if not isinstance(tool, Mapping):
                continue
            name = tool.get("name")
            if not isinstance(name, str) or not name:
                continue
            doc_id = _doc_id(tool)
            if doc_id in self._tools:
                continue
            self._tools[doc_id] = tool
            self._exact[name.lower()] = doc_id
            qualified = f"{tool.get('tool_group', '')}__{name}"
            self._exact.setdefault(qualified.lower(), doc_id)
            self._index.add(
                doc_id,
                {
                    "name": name,
                    "description": str(tool.get("description") or ""),
                    "search_hint": _search_hint(tool),
                    "tags": _tags(tool),
                    "params": _param_names(tool.get("parameters")),
                },
                metadata={"name": name, "group": tool.get("tool_group") or ""},
            )

    def __len__(self) -> int:
        return len(self._tools)

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_relative_score: float | None = None,
    ) -> list[ToolSearchHit]:
        """Rank the corpus for one query.

        Args:
            query: A tool name or a natural-language description of the tool
                the model wants.
            top_k: The most hits to return; defaults to the index's value.
            min_relative_score: The floor; defaults to the index's value.

        Returns:
            Hits in descending score, an exact name match first.  Empty when
            the query has no token or nothing scores above the floor.
        """
        wanted = query.strip() if isinstance(query, str) else ""
        limit = max(1, top_k if top_k is not None else self.top_k)
        floor_ratio = (
            min_relative_score
            if min_relative_score is not None
            else self.min_relative_score
        )
        if not wanted:
            return []
        exact = self._exact.get(wanted.lower())
        if exact is not None:
            return [ToolSearchHit(tool=self._tools[exact], score=1.0)]
        ranked = self._index.search(wanted, top_k=limit * _CANDIDATE_FACTOR)
        if not ranked:
            return []
        floor = ranked[0].score * max(floor_ratio, 0.0)
        hits: list[ToolSearchHit] = []
        for result in ranked:
            if result.score < floor:
                continue
            hits.append(
                ToolSearchHit(tool=self._tools[result.doc_id], score=result.score)
            )
            if len(hits) >= limit:
                break
        return hits

    def definitions(self, names: Iterable[str]) -> list[ToolDefinition]:
        """Return the corpus entries whose name is in *names*, in corpus order.

        A name that repeats across groups returns every member: the identity is
        ``(name, group)``, and a hit is selected by name alone at the protocol
        level.
        """
        wanted = {name for name in names if isinstance(name, str)}
        return [tool for tool in self._tools.values() if tool.get("name") in wanted]


def search_tool_definitions(
    tools: Sequence[ToolDefinition],
    query: str,
    *,
    top_k: int = 10,
    min_relative_score: float = DEFAULT_MIN_RELATIVE_SCORE,
    field_weights: Mapping[str, float] | None = None,
) -> list[ToolSearchHit]:
    """Rank one corpus for one query, building the index for this call.

    This is the shape the gateway uses: it hands over the session's list (the
    client's tools, the resolved MCP tools and the intrinsic kinds it can
    execute) and gets hits back, with no session or gateway state involved.  A
    caller that searches the same corpus several times keeps a
    :class:`ToolSearchIndex` instead.

    Args:
        tools: The corpus, as IR tool definitions.
        query: A tool name or a natural-language description.
        top_k: The most hits to return.
        min_relative_score: The floor, as a fraction of the best score.
        field_weights: Per-field boosts; defaults to
            :data:`DEFAULT_FIELD_WEIGHTS`.

    Returns:
        Hits in descending score, an exact name match first.
    """
    return ToolSearchIndex(
        tools,
        field_weights=field_weights,
        top_k=top_k,
        min_relative_score=min_relative_score,
    ).search(query)


__all__ = [
    "DEFAULT_FIELD_WEIGHTS",
    "DEFAULT_MIN_RELATIVE_SCORE",
    "ToolSearchHit",
    "ToolSearchIndex",
    "search_tool_definitions",
    "tokenize",
]
