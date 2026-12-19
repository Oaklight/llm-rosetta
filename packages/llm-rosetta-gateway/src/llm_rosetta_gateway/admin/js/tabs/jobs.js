/**
 * jobs.js — the background job board, its own page in the rail.
 *
 * The destructive operations return 202 and do their work in the worker, so
 * this is where an operator watches them: a row per job, live progress, and
 * the actions the job's state allows.  The polling is self-scheduled — fast
 * while something is active, slow when the board is idle — because a board
 * that polls every two seconds forever is a request every two seconds.
 */

import { S, JOBS_PAGE_SIZE } from '../core/state.js';
import { t } from '../core/i18n.js';
import { api, esc } from '../core/utils.js';
import { cssValue, jsArg, raw } from '../core/html.js';
import { loadingRowHtml } from '../core/loading-state.js';
import { createPager } from '../core/pager.js';
import {
  jobActions,
  jobActiveCount,
  jobMatchesCategory,
  jobMatchesFilter,
  jobDurationText,
  jobKindLabel,
  jobProgressPct,
  jobProgressText,
  jobResultText,
  jobShortId,
  jobTimeText,
  jobStatusTag,
  jobsHaveActive,
} from '../core/jobs-view.js';

const ACTIVE_POLL_MS = 2000;
const IDLE_POLL_MS = 10000;
let _jobsLoaded = false;

/**
 * Enter the page: paint once, then keep the self-scheduled poll running.
 *
 * The poll is started here rather than from the segment that used to host the
 * board, because the page fetch and the timer have to be one decision —
 * `stopTimers()` stops the timer when the rail moves away.
 */
export function startJobsBoard() {
  loadJobs();
  scheduleJobsPoll(true);
}

/** Stop the board's own poll (called when the view is left or the app idles). */
export function stopJobsTimer() {
  if (S.jobsTimer) {
    clearInterval(S.jobsTimer);
    S.jobsTimer = null;
  }
  S._jobsPollMs = 0;
}

function scheduleJobsPoll(active) {
  const ms = active ? ACTIVE_POLL_MS : IDLE_POLL_MS;
  if (S.jobsTimer && S._jobsPollMs === ms) return;
  stopJobsTimer();
  S._jobsPollMs = ms;
  S.jobsTimer = setInterval(() => { loadJobs(); }, ms);
}

/** Fetch the board and render it.
 *
 * The pause switch belongs to the log streams: its button lives in the
 * Observability panel, so honouring it here would freeze this page with no
 * visible way to resume it.  The board carries its own Refresh button.
 */
export async function loadJobs() {
  const category = S._jobsCategory || 'ops';
  const limit = S.jobsPageSize || JOBS_PAGE_SIZE;
  const filter = S._jobsFilter || 'all';
  const body = document.getElementById('jobsBody');
  if (body && !_jobsLoaded) body.innerHTML = raw(loadingRowHtml(7));
  try {
    let url = `/admin/api/jobs?limit=${limit}&offset=${S.jobsOffset || 0}`
      + `&category=${encodeURIComponent(category)}`;
    if (filter === 'active') url += '&status=queued,running';
    else if (filter === 'failed') url += '&status=failed';
    const data = await api.get(url);
    const jobs = data.jobs || [];
    const total = Number.isFinite(data.total) ? data.total : jobs.length;
    // A poll that shrinks the list past the current page snaps to the last
    // page instead of showing a misleading empty table.
    if (!jobs.length && total > 0 && (S.jobsOffset || 0) > 0) {
      S.jobsOffset = Math.max(0, Math.floor((total - 1) / limit) * limit);
      return loadJobs();
    }
    _jobsLoaded = true;
    renderJobs(jobs, total, data.active);
    return data;
  } catch (e) {
    if (body && !_jobsLoaded) renderJobs([], 0, 0);
    return null;
  }
}

/** Pick the rows the segment shows; `all` keeps the board as it came. */
export function setJobsFilter(view) {
  S._jobsFilter = view || 'all';
  S.jobsOffset = 0;
  const seg = document.getElementById('jobsSeg');
  if (seg) {
    seg.querySelectorAll('[data-view]').forEach(el => {
      const active = el.dataset.view === S._jobsFilter;
      el.classList.toggle('active', active);
      el.setAttribute('aria-checked', String(active));
      el.tabIndex = active ? 0 : -1;
    });
  }
  loadJobs();
}

/** Pick the half of the board (request work or gateway maintenance). */
export function setJobsCategory(view) {
  S._jobsCategory = view === 'requests' ? 'requests' : 'ops';
  S.jobsOffset = 0;
  _jobsLoaded = false;
  const seg = document.getElementById('jobsKindSeg');
  if (seg) {
    seg.querySelectorAll('[data-view]').forEach(el => {
      const active = el.dataset.view === S._jobsCategory;
      el.classList.toggle('active', active);
      el.setAttribute('aria-checked', String(active));
      el.tabIndex = active ? 0 : -1;
    });
  }
  loadJobs();
}

/** Paint the rows, and choose the next poll interval from what they show. */
export function renderJobs(allJobs, total, activeCount) {
  const body = document.getElementById('jobsBody');
  if (!body) return;
  const all = allJobs || [];
  const category = S._jobsCategory || 'ops';
  const inCategory = all.filter(job => jobMatchesCategory(job, category));
  const jobs = inCategory.filter(job => jobMatchesFilter(job, S._jobsFilter || 'all'));
  // The server counts active work across the whole category; a page-local
  // count would read "0 active" whenever the active job sat on page two.
  const active = jobActiveCount(activeCount, inCategory);
  const count = document.getElementById('jobsCount');
  S.jobsTotal = Number.isFinite(total) ? total : inCategory.length;
  if (count) count.textContent = t('jobs.count', { count: S.jobsTotal, active });
  _syncJobsPager();
  if (!jobs.length) {
    const empty = S._jobsFilter && S._jobsFilter !== 'all'
      ? t('jobs.emptyFiltered')
      : category === 'requests' ? t('jobs.emptyRequests') : t('jobs.emptyOps');
    body.innerHTML = `<tr><td colspan="7" style="color:var(--text-dim)">${esc(empty)}</td></tr>`;
    scheduleJobsPoll(false);
    return;
  }
  body.innerHTML = jobs.map(job => {
    const pct = jobProgressPct(job);
    const actions = jobActions(job).map(action => {
      const label = esc(t('jobs.' + action));
      return `<button class="btn btn-sm" onclick="jobAction(${jsArg(action)}, ${jsArg(job.id)})">${label}</button>`;
    }).join(' ');
    const duration = jobDurationText(job);
    return `<tr>
      <td class="mono" title="${esc(job.id)}">${esc(jobShortId(job.id))}</td>
      <td>${esc(jobKindLabel(job.kind, t))}</td>
      <td class="col-center"><span class="${jobStatusTag(job.status)}">${esc(t('jobs.status.' + job.status))}</span></td>
      <td class="col-center"><div class="job-progress-cell"><div class="job-progress"><div class="job-progress-bar" style="width:${cssValue(pct + '%')}"></div></div>
          <span class="job-progress-text">${esc(jobProgressText(job, t))}</span></div></td>
      <td title="${esc(job.created_at || '')}">${esc(jobTimeText(job.created_at))}${duration ? `<div class="job-progress-text">${esc(duration)}</div>` : ''}</td>
      <td>${esc(jobResultText(job, t))}</td>
      <td class="col-actions">${actions}</td>
    </tr>`;
  }).join('');
  scheduleJobsPoll(jobsHaveActive(jobs));
}

// ── Jobs paging ──

let _jobsPager = null;

function _ensureJobsPager() {
  if (_jobsPager) return _jobsPager;
  _jobsPager = createPager({
    ids: {
      prev: 'jobsPrevPage', next: 'jobsNextPage', info: 'jobsPageInfo',
      jump: 'jobsPageJump', go: 'jobsPageGo',
    },
    getState: () => ({
      total: S.jobsTotal || 0,
      limit: S.jobsPageSize || JOBS_PAGE_SIZE,
      offset: S.jobsOffset || 0,
    }),
    setOffset: (offset) => { S.jobsOffset = offset; },
    onLoad: () => loadJobs(),
  });
  return _jobsPager;
}

function _syncJobsPager() {
  _ensureJobsPager().sync();
}

function onJobsPageSizeChange() {
  const sel = document.getElementById('jobsPageSize');
  if (!sel) return;
  const value = parseInt(sel.value, 10);
  if (!Number.isFinite(value) || value <= 0) return;
  S.jobsPageSize = value;
  S.jobsOffset = 0;
  loadJobs();
}

/** Run one of a row's actions, then refresh the board. */
export async function jobAction(action, id) {
  const paths = {
    cancel: 'cancel',
    retry: 'retry',
  };
  const path = paths[action];
  if (!path) return;
  const result = await api.post(`/admin/api/jobs/${encodeURIComponent(id)}/${path}`);
  if (!result.ok) {
    showToast(result.error || t('toast.jobFailed'), 'error');
    return;
  }
  showToast(t(action === 'cancel' ? 'toast.jobCancelRequested' : 'toast.jobActionDone'));
  await loadJobs();
  window.loadMetrics?.();
}

Object.assign(window, { loadJobs, jobAction, setJobsFilter, setJobsCategory, onJobsPageSizeChange, startJobsBoard, stopJobsTimer });

export { jobShortId };
