/**
 * state.js — Single mutable state object and constants for admin UI.
 *
 * Every other module imports { S } (or individual constants) from here
 * instead of declaring its own globals.
 */

// ---- Constants --------------------------------------------------------

export const LOG_LIMIT = 30;
export const OPS_LOG_LIMIT = 30;
export const KEYS_LIMIT = 20;
export const MODEL_PAGE_SIZE = 30;
export const JOBS_PAGE_SIZE = 50;
export const DUMP_PAGE_SIZE = 20;
export const INACTIVITY_TIMEOUT_MS = 30 * 60 * 1000; // fallback: 30 minutes
export const _TEST_TIMEOUT_MS = 120_000;

export const _CAP_ICONS = {};

/**
 * Populate _CAP_ICONS from model_types metadata returned by the backend.
 * Called once after config is first loaded.
 */
export function populateCapIcons(modelTypes) {
  for (const desc of modelTypes) {
    if (desc.icon_svg) _CAP_ICONS[desc.name] = desc.icon_svg;
  }
}

// ---- Mutable state ----------------------------------------------------

export const S = {
  currentTab: localStorage.getItem('llm-rosetta-tab') || 'providers',
  // The boot script resolved the stored name against the registry and wrote
  // the winner to data-scheme; a name this build no longer ships never
  // reaches the Settings picker.
  currentScheme: document.documentElement.getAttribute('data-scheme')
    || localStorage.getItem('llm-rosetta-scheme') || 'minimal',
  currentMode: localStorage.getItem('llm-rosetta-mode') || 'light',
  currentLang: localStorage.getItem('llm-rosetta-lang') || 'en',
  configData: null,
  // Session lifetimes reported by /admin/api/auth-check: minutes of idle
  // before the panel signs out (0 = never) and days a "stay signed in"
  // session lasts (0 = the login page does not offer it).
  // `false` means the server has no admin password; `undefined` means
  // /auth-check has not answered yet.
  requiresAuth: undefined,
  idleMinutes: undefined,
  rememberDays: undefined,
  // Whether the session on screen is a "stay signed in" one.  Such a session
  // is exempt from the idle window on the server, so the panel arms no
  // inactivity timer for it — the timer signs the session out.
  rememberedSession: false,
  _credentialVisible: true,
  _providerFilter: 'all',
  _providerShimFilter: '',
  _providerSortKey: '',
  _providerSortDir: 'asc',
  _modelDomain: 'all',
  keysData: null,
  keyUsage: null,
  keyUsageWindow: '5h',
  logKeyLabels: [],
  internalToken: null,
  jobsOffset: 0,
  jobsPageSize: JOBS_PAGE_SIZE,
  jobsTotal: 0,
  logOffset: 0,
  logPageSize: LOG_LIMIT,
  // Total rows behind the current Request Log page; the jump box clamps to it.
  logTotal: 0,
  keysOffset: 0,
  keysPageSize: KEYS_LIMIT,
  // Total filtered keys (before slice); drives the keys pager.
  keysTotal: 0,
  // Model-list paging, view signature and cross-page selection.
  modelOffset: 0,
  modelPageSize: MODEL_PAGE_SIZE,
  modelTotal: 0,
  _modelFocus: null,
  _modelViewKey: '',
  _selectedModels: new Set(),
  dashboardTimer: null,
  logTimer: null,
  healthTimer: null,
  logPaused: false,
  expandedLogRows: new Set(),
  _dashboardRefreshMs: parseInt(localStorage.getItem('dashboardRefreshMs') || '3000', 10),
  _editingProviderName: null,
  _providerViewMode: localStorage.getItem('provider-view') || 'grid',
  _modelSortKey: 'name',
  _modelSortDir: 'asc',
  // Empty key = keep the server's order until a column is clicked.
  _keysSortKey: '',
  _keysSortDir: 'asc',
  _pendingDeleteProvider: '',
  _keyFieldIsMulti: false,
  _keyFieldVisible: false,
  _fetchedModels: [],
  _fetchProvider: '',
  _profilingEnabled: false,
  _captureEnabled: false,
  _dumpPage: 0,
  // Provider and model values the dump store holds; null means "fetch it".
  _dumpFacets: null,
  // Pages the filtered dump list spans; set by renderDumps.
  _dumpTotalPages: 1,
  _lastPersistence: null,
  _lastTotalReq: 0,
  _testAbortCtrl: null,
  _testTaskId: null,
  _testPollTimer: null,
  _testElapsedTimer: null,
  _matryoshkaModel: '',
  opsLogOffset: 0,
  opsLogTimer: null,
  expandedOpsLogRows: new Set(),
  // Total rows behind the current Server Ops Log page.
  opsLogTotal: 0,
  _logView: 'requests',
};
