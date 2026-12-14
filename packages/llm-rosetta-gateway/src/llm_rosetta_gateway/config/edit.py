"""Headless editing of a gateway config document.

The interactive ``gateway configure`` command and any future caller work on a
:class:`ConfigDraft`.  A draft is the raw JSONC document loaded into memory,
changed without touching the file, validated, then written once under the
config lock.  Prompting belongs to the CLI; this module never reads stdin.

The *raw* document is kept so ``${ENV}`` placeholders survive an edit.  A
validation pass expands a copy and builds the enabled providers with the same
builder the gateway uses at startup.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import hmac
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from llm_rosetta.api import MODEL_TYPES, get_shim, retired_names

from .document import ConfigDocument, ConfigDocumentError, ProviderRemoval
from .groups import parse_provider_groups
from .io import JsoncConfigIO, config_lock, write_config
from .loader import discover_config, search_paths
from .providers import build_provider_info, known_provider_types
from .references import model_provider_names
from .settings import resolve_data_dir

_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([^}]+)\}")
_PROVIDER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

#: The sentinel a caller uses when a field should keep its stored value.
KEEP = object()

#: The sections the wizard creates when it starts from a missing file.
_EMPTY_DOCUMENT: dict[str, Any] = {
    "providers": {},
    "models": {},
    "server": {},
}


class ConfigEditError(ValueError):
    """A draft cannot be changed or saved as requested."""


class ConfigConflict(ConfigEditError):
    """The file changed on disk after the draft was loaded."""

    def __init__(self, path: str) -> None:
        super().__init__(
            f"{path} changed on disk after this draft was loaded; "
            "reload the config before saving"
        )


@dataclass
class Validation:
    """What a validation pass found.

    Attributes:
        errors: Problems that make the document unsafe to save.
        warnings: Conditions the operator should know about, but which do not
            stop the write (an unset API-key environment variable, for
            example).
    """

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether the document has no blocking errors."""
        return not self.errors


@dataclass(frozen=True)
class CommitResult:
    """The outcome of :meth:`ConfigDraft.commit`.

    Attributes:
        path: The file the draft writes.
        changed: Whether the file was written.
        warnings: Validation warnings seen before the write.
        previous_kept: Whether a ``.prev`` copy of an existing file was kept.
    """

    path: str
    changed: bool
    warnings: tuple[str, ...] = ()
    previous_kept: bool = False


def expand_env(value: Any) -> Any:
    """Return *value* with ``${ENV}`` placeholders resolved, leaving it intact.

    The loader substitutes placeholders in the document text before parsing.
    A raw draft still carries them, so validation expands a copy to reach the
    same answer the gateway would.  An unset variable keeps its placeholder,
    which is exactly what the loader does.
    """
    if isinstance(value, str):
        return _ENV_PLACEHOLDER_RE.sub(
            lambda match: os.environ.get(match.group(1), match.group(0)), value
        )
    if isinstance(value, list):
        return [expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: expand_env(item) for key, item in value.items()}
    return value


def default_config_path() -> str:
    """Return the ROOT path used when a config is created from scratch."""
    return search_paths()[0]


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except FileNotFoundError:
        return None


def default_key_env(name: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper()
    if not value:
        value = "PROVIDER"
    if value[0].isdigit():
        value = "PROVIDER_" + value
    return value + "_API_KEY"


def _has_placeholder(value: Any) -> bool:
    return isinstance(value, str) and bool(_ENV_PLACEHOLDER_RE.search(value))


def _redaction_token(value: Any, key: bytes) -> str:
    """Return a short, non-reversible token that distinguishes two secrets.

    The key is random per displayed diff, so an equal value gets an equal token
    (no spurious change) while a different value gets a different token (the
    change stays visible).  Without the key the token cannot be brute-forced
    back into a short password.
    """
    if isinstance(value, str):
        payload = value.encode("utf-8")
    else:
        payload = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
    digest = hmac.new(key, payload, hashlib.sha256).hexdigest()[:8]
    return f"*** redacted ({digest}) ***"


def _masked_for_review(document: dict[str, Any], key: bytes) -> dict[str, Any]:
    """Return a copy with credentials replaced, for a displayed diff.

    An ``${ENV}`` placeholder stays visible: it names a variable rather than
    holding a secret, and the operator needs to see which variable is used.
    A literal credential is redacted on both sides of the diff so the output
    can be pasted into a ticket or a chat.
    """
    masked = copy.deepcopy(document)
    for section, providers in masked.items():
        if not isinstance(providers, dict):
            continue
        if section != "providers" and not section.endswith("_providers"):
            continue
        for entry in providers.values():
            if not isinstance(entry, dict):
                continue
            value = entry.get("api_key")
            if value and not _has_placeholder(value):
                entry["api_key"] = _redaction_token(value, key)
    server = masked.get("server")
    if isinstance(server, dict) and server.get("admin_password"):
        server["admin_password"] = _redaction_token(server["admin_password"], key)
    return masked


def _model_providers(value: Any) -> list[str]:
    """Return every provider name a model entry names."""
    return model_provider_names(value)


def _provider_section_name(model_type: str) -> str:
    return "providers" if model_type == "llm" else f"{model_type}_providers"


def _declares_typed_face(entry: dict[str, Any]) -> bool:
    """Whether a provider entry declares a typed (non-LLM) endpoint only.

    ``embeddings_shim`` / ``embeddings_format`` and their siblings are read by
    the loader's typed pools, not by the chat builder.  An entry that names
    none of ``shim`` / ``type`` but declares such a face has no chat identity
    to validate here.
    """
    from .typed import _typed_descriptors, declares_typed_endpoint

    return any(
        declares_typed_endpoint(entry, descriptor)
        for descriptor in _typed_descriptors()
    )


@dataclass
class ConfigDraft:
    """A raw gateway config document being edited in memory.

    Attributes:
        path: Absolute path of the config file.
        data: The mutable document.
        original: A deep copy of the document as loaded, used for the diff.
    """

    path: str
    data: dict[str, Any]
    original: dict[str, Any]
    _initial_text: str | None = field(default=None, repr=False)
    _existed: bool = field(default=False, repr=False)
    _migration_pending: bool = field(default=False, repr=False)

    @classmethod
    def load(
        cls,
        path: str | None = None,
        *,
        create: bool = True,
        defer_migration_write: bool = False,
    ) -> ConfigDraft:
        """Read a config into a draft, or start an empty one.

        Args:
            path: An explicit config path.  When omitted, the normal discovery
                order is used.
            create: Start from an empty document when no file exists.  With
                ``False`` a missing file raises :class:`ConfigEditError`.
            defer_migration_write: Read the document without writing back the
                load-time migration.  The draft then holds the migrated
                document while the file on disk stays as it is, and
                :attr:`migration_pending` says so.  A caller that must not
                touch the file (a command that only shows a document) passes
                ``True``; committing such a draft would write the migration
                out as a side effect of an unrelated edit, so such a caller
                refuses instead.

        Returns:
            The loaded draft.

        Raises:
            ConfigEditError: No file was found and *create* is false, the path
                is a directory, or a loaded section has the wrong shape.
        """
        resolved = discover_config(path)
        if resolved is None:
            if not create:
                raise ConfigEditError(
                    "No config file found. Searched: " + ", ".join(search_paths())
                )
            resolved = path or default_config_path()
        resolved = os.path.abspath(os.path.expanduser(resolved))
        if os.path.isdir(resolved):
            raise ConfigEditError(f"{resolved!r} is a directory, not a config file")

        pending = False
        if os.path.isfile(resolved):
            reader = JsoncConfigIO()
            data = reader.load_raw(resolved, defer_write=defer_migration_write)
            pending = defer_migration_write and reader.last_load_changed
            if not isinstance(data, dict):
                raise ConfigEditError(f"{resolved!r} does not hold a JSON object")
            text = _read_text(resolved)
            existed = True
        else:
            if not create:
                raise ConfigEditError(f"Config file not found: {resolved}")
            data = copy.deepcopy(_EMPTY_DOCUMENT)
            text = None
            existed = False

        for section in ("providers", "models", "server"):
            value = data.setdefault(section, {})
            if not isinstance(value, dict):
                raise ConfigEditError(
                    f"{resolved!r}: the {section!r} section must be an object"
                )
        return cls(
            path=resolved,
            data=data,
            original=copy.deepcopy(data),
            _initial_text=text,
            _existed=existed,
            _migration_pending=pending,
        )

    @property
    def migration_pending(self) -> bool:
        """Whether the file on disk is behind the document this draft holds.

        ``True`` only for a draft loaded with ``defer_migration_write``: a
        load-time step had work to do, the draft carries the migrated
        document, and nothing was written.
        """
        return self._migration_pending

    @property
    def changed(self) -> bool:
        """Whether the draft differs from the document as loaded."""
        return self.data != self.original

    def reload(self) -> None:
        """Discard the draft and read the file again.

        Raises:
            ConfigEditError: The file is gone or no longer holds an object.
        """
        fresh = type(self).load(
            self.path,
            create=False,
            defer_migration_write=self._migration_pending,
        )
        self.data = fresh.data
        self.original = fresh.original
        self._initial_text = fresh._initial_text
        self._existed = fresh._existed
        self._migration_pending = fresh._migration_pending

    def _mapping(self, section: str) -> dict[str, Any]:
        value = self.data.get(section)
        if not isinstance(value, dict):
            raise ConfigEditError(f"the {section!r} section must be an object")
        return value

    @property
    def providers(self) -> dict[str, Any]:
        """The document's ``providers`` mapping."""
        return self._mapping("providers")

    @property
    def models(self) -> dict[str, Any]:
        """The document's ``models`` mapping."""
        return self._mapping("models")

    @property
    def server(self) -> dict[str, Any]:
        """The document's ``server`` mapping."""
        return self._mapping("server")

    @property
    def debug(self) -> dict[str, Any]:
        """The document's ``debug`` mapping, created when absent."""
        value = self.data.setdefault("debug", {})
        if not isinstance(value, dict):
            raise ConfigEditError("the 'debug' section must be an object")
        return value

    def provider_names(self) -> list[str]:
        """Return the configured provider names in document order."""
        return [name for name in self.providers if isinstance(name, str)]

    def provider_type(self, name: str) -> str:
        """Return the type or shim a provider entry names."""
        entry = self.providers.get(name)
        if not isinstance(entry, dict):
            return name
        value = entry.get("type", name)
        return value if isinstance(value, str) and value else name

    def add_provider(
        self,
        name: str,
        type_name: str | None = None,
        *,
        base_url: str | None = None,
        api_key: Any = KEEP,
        api_key_env: str | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        """Add a provider entry to the draft.

        Args:
            name: The config key, e.g. ``openai`` or ``openai-work``.
            type_name: The base format or shim.  Defaults to *name*.
            base_url: The upstream URL.  Defaults to the shim's connection
                default, when it declares one.
            api_key: The stored credential.  ``KEEP`` selects an environment
                placeholder; ``None`` stores no key.
            api_key_env: The environment variable used by the placeholder.
            enabled: Whether the entry starts enabled.

        Returns:
            The entry written to the document.

        Raises:
            ConfigEditError: The name is invalid or already used, the type is
                unknown, or no base URL could be found.
        """
        name = name.strip()
        if not _PROVIDER_NAME_RE.match(name):
            raise ConfigEditError(
                "provider names may contain letters, digits, '.', '_' and '-'"
            )
        providers = self.providers
        if name in providers:
            raise ConfigEditError(f"provider {name!r} already exists")

        type_name = (type_name or name).strip()
        try:
            retired_names.check_not_retired(type_name, retired_names.PROVIDER_TYPE)
        except ValueError as exc:
            raise ConfigEditError(str(exc)) from exc
        shim = get_shim(type_name)
        if shim is None and type_name not in known_provider_types():
            raise ConfigEditError(
                f"unknown provider type or shim {type_name!r}; "
                "use a base format or a vendor shim name"
            )

        if not base_url:
            base_url = (shim.connection.base_url if shim is not None else "") or ""
        base_url = base_url.strip()
        if not base_url:
            raise ConfigEditError(
                f"provider {name!r} needs a base URL: {type_name!r} has no "
                "vendor default"
            )

        if api_key is KEEP:
            if shim is not None and shim.connection.keyless:
                api_key = None
            else:
                env = (
                    api_key_env
                    or (shim.connection.api_key_env if shim is not None else None)
                    or default_key_env(name)
                )
                api_key = "${" + env + "}"

        entry: dict[str, Any] = {}
        if type_name != name:
            entry["type"] = type_name
        entry["base_url"] = base_url
        if api_key:
            entry["api_key"] = str(api_key)
        if not enabled:
            entry["enabled"] = False
        providers[name] = entry
        return entry

    def update_provider(
        self,
        name: str,
        *,
        type_name: Any = KEEP,
        base_url: Any = KEEP,
        api_key: Any = KEEP,
        enabled: Any = KEEP,
        proxy: Any = KEEP,
    ) -> dict[str, Any]:
        """Change fields of an existing provider, keeping the rest.

        Args:
            name: The provider's config key.
            type_name: A new base format or shim, or ``KEEP``.
            base_url: A new upstream URL, or ``KEEP``.
            api_key: A new credential, ``None`` to remove it, or ``KEEP``.
            enabled: ``False`` disables the entry; ``True`` removes the flag.
            proxy: A per-provider proxy URL, ``None`` to remove it, or ``KEEP``.

        Returns:
            The updated entry.

        Raises:
            ConfigEditError: The provider is missing or the new type is invalid.
        """
        providers = self.providers
        entry = providers.get(name)
        if not isinstance(entry, dict):
            raise ConfigEditError(f"provider {name!r} does not exist")

        if type_name is not KEEP:
            type_name = str(type_name).strip()
            try:
                retired_names.check_not_retired(type_name, retired_names.PROVIDER_TYPE)
            except ValueError as exc:
                raise ConfigEditError(str(exc)) from exc
            shim = get_shim(type_name)
            if shim is None and type_name not in known_provider_types():
                raise ConfigEditError(
                    f"unknown provider type or shim {type_name!r}; "
                    "use a base format or a vendor shim name"
                )
            if type_name == name:
                entry.pop("type", None)
            else:
                entry["type"] = type_name

        if base_url is not KEEP:
            value = str(base_url or "").strip()
            if not value:
                raise ConfigEditError(f"provider {name!r} needs a base URL")
            entry["base_url"] = value

        if api_key is not KEEP:
            if api_key:
                entry["api_key"] = str(api_key)
            else:
                entry.pop("api_key", None)

        if enabled is not KEEP:
            if enabled:
                entry.pop("enabled", None)
            else:
                entry["enabled"] = False

        if proxy is not KEEP:
            if proxy:
                entry["proxy"] = str(proxy)
            else:
                entry.pop("proxy", None)
        return entry

    @staticmethod
    def model_providers(value: Any) -> list[str]:
        """Return every provider name a model entry names."""
        return _model_providers(value)

    def models_using_provider(self, name: str) -> list[str]:
        """Return the model names that route through *name*."""
        return ConfigDocument(self.data).models_using_provider(name)

    def rename_provider(self, rename_from: str, name: str) -> None:
        """Rename a provider and rewrite every model reference to it.

        Args:
            rename_from: The provider's current config key.
            name: The new config key.

        Raises:
            ConfigEditError: The old provider is missing or the new name is
                already used.
        """
        try:
            ConfigDocument(self.data).rename_provider(rename_from, name)
        except ConfigDocumentError as exc:
            raise ConfigEditError(str(exc)) from exc

    def remove_provider(self, name: str, *, cascade: str = "refuse") -> ProviderRemoval:
        """Remove a provider entry.

        Args:
            name: The provider's config key.
            cascade: ``"refuse"`` stops when a model still names the provider;
                ``"trim"`` removes the provider's lanes and deletes a model
                only when no lane remains; ``"delete"`` deletes every affected
                model whole.

        Returns:
            The models that were trimmed or deleted with the provider.

        Raises:
            ConfigEditError: The provider is missing, the mode is unknown, or
                models still use it while *cascade* is ``"refuse"``.
        """
        try:
            return ConfigDocument(self.data).remove_provider(name, cascade=cascade)
        except ConfigDocumentError as exc:
            raise ConfigEditError(str(exc)) from exc

    def remove_lane(
        self,
        model: str,
        provider: str,
        upstream: str | None = None,
        *,
        exact: bool = False,
    ) -> bool:
        """Remove one provider lane from a model, leaving its other lanes.

        The last lane is refused: deleting the model is a different action.

        Args:
            model: The model entry's name.
            provider: The provider whose lane is removed.
            upstream: The lane's upstream model, or ``None`` when the provider
                appears once.
            exact: Use *upstream* as the lane key without re-resolving it.

        Returns:
            ``True`` when a lane was removed.  ``False`` when the model does
            not name that lane, including a single-provider entry that names
            a different provider.

        Raises:
            ConfigEditError: The model is missing, the lane is ambiguous, the
                entry is not a shape that can hold lanes, or it is the model's
                last lane.
        """
        try:
            return ConfigDocument(self.data).remove_lane(
                model, provider, upstream, exact=exact
            )
        except ConfigDocumentError as exc:
            raise ConfigEditError(str(exc)) from exc

    def add_model(
        self,
        name: str,
        provider: str,
        *,
        upstream_model: str | None = None,
        model_type: str = "llm",
        capabilities: list[str] | None = None,
        replace: bool = False,
    ) -> dict[str, Any]:
        """Add a model routing entry to the draft.

        Args:
            name: The public model name.
            provider: The configured provider that serves it.
            upstream_model: The vendor's model id, when it differs.
            model_type: One of the registered model types.
            capabilities: Explicit capabilities; omit to use the shim default.
            replace: Overwrite an existing entry instead of refusing.

        Returns:
            The entry written to the document.

        Raises:
            ConfigEditError: The model exists, the type is unknown, or the
                provider is not configured for that model type.
        """
        name = name.strip()
        if not name:
            raise ConfigEditError("a model name is required")
        if model_type not in MODEL_TYPES:
            raise ConfigEditError(
                f"unknown model type {model_type!r}; expected one of "
                + ", ".join(MODEL_TYPES)
            )
        section = self.data.get(_provider_section_name(model_type))
        if not isinstance(section, dict) or provider not in section:
            raise ConfigEditError(
                f"provider {provider!r} is not configured for {model_type}"
            )
        models = self.models
        if name in models and not replace:
            raise ConfigEditError(f"model {name!r} already exists")

        fields: dict[str, Any] = {}
        if model_type != "llm":
            fields["type"] = model_type
        if capabilities:
            fields["capabilities"] = list(capabilities)
        # The provider and its upstream are the document layer's to write;
        # this method only decides the fields the model carries.
        return ConfigDocument(self.data).set_model(
            name,
            provider,
            upstream_model=upstream_model,
            fields=fields,
        )

    def remove_model(self, name: str) -> None:
        """Remove one model entry.

        Raises:
            ConfigEditError: The model is missing.
        """
        models = self.models
        if name not in models:
            raise ConfigEditError(f"model {name!r} does not exist")
        del models[name]

    def set_server(self, **values: Any) -> None:
        """Change ``server`` fields, removing those passed as ``None``."""
        server = self.server
        for key, value in values.items():
            if value is None or value == "":
                server.pop(key, None)
            else:
                server[key] = value

    def set_debug(self, **values: Any) -> None:
        """Change ``debug`` fields, removing those passed as ``None``."""
        debug = self.debug
        for key, value in values.items():
            if value is None or value == "":
                debug.pop(key, None)
            else:
                debug[key] = value

    def set_admin_password(self, password: str | None) -> None:
        """Set or remove the admin password.

        Args:
            password: The new password, or ``None`` to remove it.

        Raises:
            ConfigEditError: The password is shorter than four characters.
        """
        server = self.server
        if password is None:
            server.pop("admin_password", None)
            return
        if len(password) < 4:
            raise ConfigEditError("the admin password must be at least 4 characters")
        server["admin_password"] = password

    def _validate_providers(
        self, providers: dict[str, Any], server: dict[str, Any]
    ) -> Validation:
        """Validate every enabled provider through the startup builder."""
        result = Validation()
        data_dir = resolve_data_dir(server.get("data_dir"), self.path)
        for name, entry in providers.items():
            if not isinstance(name, str) or not name:
                result.errors.append("provider names must be non-empty strings")
                continue
            if not isinstance(entry, dict):
                result.errors.append(f"provider {name!r} must be an object")
                continue
            if entry.get("enabled", True) is False:
                continue
            # ``shim:`` wins over ``type:``, the same precedence
            # ``config.resolve`` gives a provider entry.
            declared = entry.get("shim") or entry.get("type")
            if declared is None and _declares_typed_face(entry):
                # A typed-only entry (an embeddings lane with no chat identity)
                # is validated by the loader through its own face key; the chat
                # builder has nothing to say about it.
                continue
            type_name = str(declared or name)
            try:
                shim = get_shim(type_name)
                if shim is not None:
                    provider_type, shim_name = shim.format, shim.name
                else:
                    provider_type, shim_name = type_name, None
                    if provider_type not in known_provider_types():
                        raise ConfigEditError(
                            f"unknown provider type or shim {type_name!r}"
                        )
                build_provider_info(
                    provider_type,
                    expand_env(entry),
                    shim_name=shim_name,
                    config_name=name,
                    data_dir=data_dir,
                    quiet=True,
                )
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                result.errors.append(f"provider {name!r}: {exc}")
            key = entry.get("api_key")
            if isinstance(key, str):
                for env_name in _ENV_PLACEHOLDER_RE.findall(key):
                    if env_name not in os.environ:
                        result.warnings.append(
                            f"provider {name!r}: environment variable "
                            f"{env_name} is not set"
                        )
        return result

    @staticmethod
    def _validate_server(server: dict[str, Any]) -> list[str]:
        """Validate the server section's typed fields."""
        errors: list[str] = []
        port = server.get("port")
        if port not in (None, "") and not _has_placeholder(port):
            try:
                port_number = int(port)
            except (TypeError, ValueError):
                errors.append(f"server.port must be a number, got {port!r}")
            else:
                if not 1 <= port_number <= 65535:
                    errors.append("server.port must be between 1 and 65535")
        host = server.get("host")
        if (
            isinstance(host, str)
            and host
            and not _has_placeholder(host)
            and not host.strip()
        ):
            errors.append("server.host must not be empty")
        if bool(server.get("tls_cert")) != bool(server.get("tls_key")):
            errors.append("server.tls_cert and server.tls_key must be set together")
        password = server.get("admin_password")
        if isinstance(password, str) and _ENV_PLACEHOLDER_RE.search(password):
            errors.append(
                "server.admin_password must be a literal value, not an "
                "environment placeholder"
            )
        return errors

    @staticmethod
    def _declared_model_type(value: Any) -> str:
        """The model type a model entry declares, ``llm`` when it names none."""
        if isinstance(value, dict):
            declared = value.get("type", "llm")
            if isinstance(declared, str) and declared:
                return declared
        return "llm"

    def _provider_is_known(
        self,
        model_type: str,
        provider: str,
        providers: dict[str, Any],
        section: dict[str, Any],
        llm_ids: set[str],
        typed_ids: dict[str, set[str]],
        descriptor: Any,
    ) -> bool:
        """Whether *provider* can serve *model_type* in this document."""
        if model_type == "llm":
            return provider in providers or provider in llm_ids
        if provider in section or provider in typed_ids.get(model_type, set()):
            return True
        if descriptor is None:
            return False
        from .typed import declares_typed_endpoint

        cfg = providers.get(provider)
        return cfg is not None and declares_typed_endpoint(cfg, descriptor)

    def _validate_models(
        self,
        models: dict[str, Any],
        providers: dict[str, Any],
        llm_extra: set[str] | None = None,
        typed_extra: dict[str, set[str]] | None = None,
    ) -> list[str]:
        """Validate every model's type and provider references.

        *llm_extra* holds the LLM runtime ids ``provider_groups`` compiles
        (``<group>/<channel>``), and *typed_extra* maps a typed model type to
        the group ids that declare its face.  A typed model may name a group
        id only for the type the group actually declares, and an LLM model may
        not name one at all: the group id is a typed-face entry, not a chat
        provider.

        A typed model may also name a unified ``providers:`` entry that
        declares that type's endpoint; the loader admits it to the typed pool
        even though it is not in the legacy ``<type>_providers`` section.
        """
        from ..model_types import get_model_type

        llm_ids = llm_extra or set()
        typed_ids = typed_extra or {}
        errors: list[str] = []
        for name, value in models.items():
            refs = _model_providers(value)
            if not refs:
                errors.append(f"model {name!r} names no provider")
                continue
            model_type = self._declared_model_type(value)
            if model_type not in MODEL_TYPES:
                errors.append(
                    f"model {name!r}: unknown type {model_type!r}; expected one "
                    "of " + ", ".join(MODEL_TYPES)
                )
                continue
            if model_type == "llm":
                section: dict[str, Any] = providers
                descriptor = None
            else:
                raw_section = self.data.get(_provider_section_name(model_type)) or {}
                section = raw_section if isinstance(raw_section, dict) else {}
                descriptor = get_model_type(model_type)
            for provider in refs:
                if not self._provider_is_known(
                    model_type,
                    provider,
                    providers,
                    section,
                    llm_ids,
                    typed_ids,
                    descriptor,
                ):
                    errors.append(
                        f"model {name!r} names provider {provider!r}, which is "
                        f"not configured for {model_type}"
                    )
        return errors

    @staticmethod
    def _validate_debug(debug: dict[str, Any]) -> list[str]:
        """Validate the debug section's closed-choice fields."""
        log_format = debug.get("log_format")
        if log_format not in (None, "auto", "text", "json"):
            return [
                f"debug.log_format must be 'auto', 'text' or 'json', got {log_format!r}"
            ]
        return []

    def validate(self) -> Validation:
        """Check the draft without writing it.

        Returns:
            The errors that block a save and the warnings that do not.
        """
        errors: list[str] = []
        warnings: list[str] = []
        providers = self.data.get("providers") or {}
        models = self.data.get("models") or {}
        server = self.data.get("server") or {}
        debug = self.data.get("debug") or {}

        if not isinstance(providers, dict):
            errors.append("providers must be an object")
            providers = {}
        if not isinstance(models, dict):
            errors.append("models must be an object")
            models = {}
        if not isinstance(server, dict):
            errors.append("server must be an object")
            server = {}
        if not isinstance(debug, dict):
            errors.append("debug must be an object")
            debug = {}

        provider_result = self._validate_providers(providers, server)
        errors.extend(provider_result.errors)
        warnings.extend(provider_result.warnings)
        # ``provider_groups`` is additive; validate its ids, keys and channel
        # references here so a headless edit is refused before the write, the
        # same way the admin preflight refuses a flat provider.  A valid
        # compilation also tells the model check about the compiled channel
        # ids a model may name.
        llm_ids: set[str] = set()
        typed_ids: dict[str, set[str]] = {}
        try:
            compilation = parse_provider_groups(
                self.data.get("provider_groups"), providers
            )
            llm_ids = set(compilation.compiled)
            for group_id, meta in compilation.groups.items():
                for type_name in meta.get("typed_faces") or ():
                    typed_ids.setdefault(type_name, set()).add(group_id)
        except ValueError as exc:
            errors.append(str(exc))
        errors.extend(self._validate_server(server))
        errors.extend(self._validate_models(models, providers, llm_ids, typed_ids))
        errors.extend(self._validate_debug(debug))

        if not providers and not self.data.get("provider_groups"):
            warnings.append("no providers configured")
        if not models:
            warnings.append("no models configured")
        return Validation(errors=errors, warnings=warnings)

    def diff(self) -> str:
        """Return a unified diff between the loaded and edited documents.

        Literal credentials are replaced with a per-review token on both
        sides: the secret stays hidden, an unchanged secret produces no
        spurious line, and a changed secret remains visible.  The output is
        safe to show in a review or paste into a ticket.
        """
        key = os.urandom(16)
        before = json.dumps(
            _masked_for_review(self.original, key), indent=2, ensure_ascii=False
        ).splitlines()
        after = json.dumps(
            _masked_for_review(self.data, key), indent=2, ensure_ascii=False
        ).splitlines()
        return "\n".join(
            difflib.unified_diff(
                before,
                after,
                fromfile=f"{self.path} (current)",
                tofile=f"{self.path} (edited)",
                lineterm="",
            )
        )

    def commit(self) -> CommitResult:
        """Validate and write the draft once, under the config lock.

        Returns:
            The write outcome.

        Raises:
            ConfigEditError: Validation failed.
            ConfigConflict: The file changed after the draft was loaded.
        """
        validation = self.validate()
        if validation.errors:
            raise ConfigEditError("\n".join(validation.errors))
        if not self.changed:
            return CommitResult(self.path, False, tuple(validation.warnings))

        previous_kept = self._existed
        with config_lock(self.path):
            current = _read_text(self.path)
            if current != self._initial_text:
                raise ConfigConflict(self.path)
            write_config(self.path, self.data)
            self._initial_text = _read_text(self.path)

        self.original = copy.deepcopy(self.data)
        self._existed = True
        return CommitResult(
            self.path,
            True,
            tuple(validation.warnings),
            previous_kept=previous_kept,
        )
