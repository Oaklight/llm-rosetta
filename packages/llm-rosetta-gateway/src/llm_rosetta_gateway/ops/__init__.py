"""Unified gateway operations layer.

Every gateway action is an :class:`OpsBase` subclass with automatic
audit recording.  Route handlers construct an Ops object and call
:meth:`~OpsBase.execute` — the base class handles recording.

.. code-block:: python

    result = await OpsClearData(request.app.ops_ctx, table="request_log").execute()
"""

from .base import OpsBase, OpsContext
from .config import OpsConfigChange
from .credentials import OpsCredentialAccess, OpsCredentialChange, OpsCredentialFailure
from .diagnostics import OpsCaptureChange, OpsProfilingChange
from .jobs import OpsJobAction
from .proxy import OpsProxyRequest
from .rejected import OpsRejectedRequest
from .lifecycle import (
    OpsAdminSetup,
    OpsConfigReload,
    OpsGatewayShutdown,
    OpsGatewayStartup,
)
from .provider_validation import (
    OpsProviderValidation,
    OpsStartupValidation,
    startup_validation_entry,
)
from .extensions import (
    OpsExtensionCliInstall,
    OpsExtensionRemove,
    OpsExtensionUpdate,
)
from .keys import OpsKeyCreate, OpsKeyDelete, OpsKeyRotate, OpsKeyUpdate
from .security import (
    OpsAdminLoginFailed,
    OpsPasswordChange,
    OpsSelfUpdate,
    OpsSessionLogoutAll,
    OpsTokenRotate,
)
from .data import (
    OpsBackfillStep,
    OpsClearData,
    OpsClearOpsLog,
    OpsCleanupData,
    OpsDeleteErrorDump,
    OpsPeriodicCleanup,
    OpsPrune,
    OpsRebuildMetrics,
    OpsTrimData,
    OpsVacuum,
)

__all__ = [
    "OpsAdminSetup",
    "OpsBackfillStep",
    "OpsBase",
    "OpsCleanupData",
    "OpsConfigChange",
    "OpsCredentialAccess",
    "OpsCredentialChange",
    "OpsCredentialFailure",
    "OpsCaptureChange",
    "OpsConfigReload",
    "OpsClearData",
    "OpsClearOpsLog",
    "OpsContext",
    "OpsDeleteErrorDump",
    "OpsExtensionCliInstall",
    "OpsExtensionRemove",
    "OpsExtensionUpdate",
    "OpsGatewayShutdown",
    "OpsAdminLoginFailed",
    "OpsGatewayStartup",
    "OpsKeyCreate",
    "OpsKeyDelete",
    "OpsKeyRotate",
    "OpsJobAction",
    "OpsKeyUpdate",
    "OpsPasswordChange",
    "OpsPeriodicCleanup",
    "OpsPrune",
    "OpsProfilingChange",
    "OpsProxyRequest",
    "OpsProviderValidation",
    "startup_validation_entry",
    "OpsRebuildMetrics",
    "OpsRejectedRequest",
    "OpsSelfUpdate",
    "OpsStartupValidation",
    "OpsTrimData",
    "OpsSessionLogoutAll",
    "OpsTokenRotate",
    "OpsVacuum",
]
