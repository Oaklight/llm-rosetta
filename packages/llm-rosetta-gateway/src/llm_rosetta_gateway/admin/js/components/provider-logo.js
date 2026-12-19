/** provider-logo.js — shared provider logo markup with the Rosetta Stone fallback.
 *
 *  Provider logos are optional and may fail to load (a missing file, a broken
 *  URL, an unreachable remote image).  Every provider surface uses the same
 *  neutral stone silhouette as the fallback so a missing logo never leaves an
 *  empty hole or a misleading initial.  The silhouette is the console brand
 *  mark, in the current text colour.
 *
 *  A logo may also declare a dark-theme variant (`logo_dark`).  The markup
 *  keeps both URLs and swaps them when the console mode changes; without a
 *  dark variant, a small canvas luminance check adds a contrasting chip only
 *  when the mark would otherwise vanish against the current background.
 */
import { logoUrl } from '../core/html.js';
import { esc } from '../core/utils.js';

const STONE_POINTS = '515.98,348.14 515.55,328.91 514.63,310.81 513.2,293.83 511.28,277.96 508.87,263.22 505.96,249.61 502.55,237.11 498.64,225.74 492.04,210.36 484.94,194.14 479.55,182.21 475.87,174.57 474.38,172.06 473.37,170.33 472.32,168.56 471.25,166.75 470.15,164.89 469.03,162.98 467.87,161.02 466.69,159.02 465.48,156.98 464.36,154.88 463.33,152.74 462.38,150.54 461.52,148.3 460.74,146.01 460.05,143.67 459.45,141.28 458.94,138.85 458.4,136.52 457.84,134.28 457.25,132.16 456.64,130.13 456.01,128.21 455.35,126.38 454.67,124.66 453.97,123.05 453.22,120.96 452.43,118.39 451.6,115.35 450.73,111.84 449.81,107.85 448.84,103.39 447.58,97.11 445.22,84.93 438.03,59.1 422.77,14.06 422.04,8.64 404.88,6.34 354.13,4.87 294.81,20.72 264.64,29.57 243.87,36.7 225.89,43.87 214.5,49.28 206.24,53.67 197.33,58.83 187.76,64.78 177.53,71.5 165.03,80.23 150.26,90.97 128.4,107.4 84.97,140.6 82.57,213.4 81.29,249.59 80.31,273.44 79.39,293.02 78.51,308.35 77.59,322.12 76.62,334.32 75.35,347.24 72.99,367.68 70.82,427.89 70.67,511.97 72.08,561.28 76.51,583.12 94.23,584.92 101.87,585.27 110.61,587.38 117.21,587.69 123.64,589.27 131.67,591.81 135.85,592.63 138.87,592.58 143.85,592.56 149.04,592.57 152.68,592.25 156.51,591.62 160.51,590.66 163.64,589.7 165.8,589.01 168.02,588.28 170.3,587.51 172.64,586.69 175.05,585.82 177.52,584.92 180.06,583.96 182.66,582.96 187.02,581.95 193.15,580.93 201.04,579.89 210.69,578.84 222.11,577.78 235.29,576.7 254.41,575.34 292.01,572.86 334.26,570.11 351.93,569.01 375.62,562.04 420.2,542.79 461.88,502.54 481.96,483.04 494.32,470.87 503.61,461.56 509.82,455.1 514.5,450.02 517.65,446.3 519.26,443.95 519.33,442.97 519.37,441.85 519.37,440.62 519.34,439.25 519.27,437.75 519.16,436.13 519.02,434.37 518.84,432.49 518.63,430.48';

/** The fallback mark; *cls* keeps the seat's size/placement class. */
export function fallbackLogoHtml(cls = '') {
  const klass = ('provider-logo-fallback ' + (cls || '')).trim();
  return '<svg class="' + esc(klass) + '" viewBox="0 0 634.78 634.78" '
    + 'fill="currentColor" aria-hidden="true" focusable="false">'
    + '<g transform="translate(22.369,18.638)">'
    + '<polygon points="' + STONE_POINTS + '"/></g></svg>';
}

function _isDark() {
  return typeof document !== 'undefined'
    && document.documentElement?.getAttribute('data-mode') === 'dark';
}

// Remember failed logo URLs briefly: a blocked host otherwise triggers a new
// request on every re-render (and a visible fallback flicker each time).
const _FAILURE_TTL_MS = 5 * 60 * 1000;
const _failedLogos = new Map();

function _isLogoFailed(url) {
  if (!url) return false;
  const at = _failedLogos.get(url);
  if (at == null) return false;
  if (Date.now() - at > _FAILURE_TTL_MS) {
    _failedLogos.delete(url);
    return false;
  }
  return true;
}

function _rememberFailedLogo(url) {
  if (url) _failedLogos.set(url, Date.now());
}

function _pair(src, darkSrc) {
  if (src && typeof src === 'object') {
    return [src.logo || src.light || '', src.logo_dark || src.dark || darkSrc || ''];
  }
  return [src || '', darkSrc || ''];
}

/** An image for *src*, or the fallback stone when the source is empty.
 *
 *  `src` may be a URL or `{logo, logo_dark}`.  Both variants stay on the
 *  element so a mode switch swaps the image without re-rendering the panel.
 */
export function logoMarkup(src, cls = '', darkSrc = '') {
  const [lightRaw, darkRaw] = _pair(src, darkSrc);
  const light = logoUrl(lightRaw || darkRaw);
  const dark = logoUrl(darkRaw || '');
  if (!light) return fallbackLogoHtml(cls);
  const activeRaw = _isDark() && dark ? darkRaw || dark : lightRaw || darkRaw;
  const active = logoUrl(activeRaw);
  if (_isLogoFailed(active)) return fallbackLogoHtml(cls);
  const variants = ` data-logo-light="${esc(light)}"${dark ? ` data-logo-dark="${esc(dark)}"` : ''}`;
  return `<img class="${esc(cls)}" src="${esc(logoUrl(activeRaw))}"${variants} alt=""`
    + ' onload="window.classifyProviderLogo&&window.classifyProviderLogo(this)"'
    + ' onerror="window.showProviderLogoFallback&&window.showProviderLogoFallback(this)">';
}

/** The URL that matches the current console mode. */
export function logoVariantUrl(light, dark = '') {
  const raw = _isDark() && dark ? dark : (light || dark || '');
  return logoUrl(raw);
}

/** Point an existing `<img>` at the mode-aware logo pair. */
export function applyLogoVariant(img, light, dark = '') {
  if (!img) return;
  const l = logoUrl(light || dark || '');
  const d = dark ? logoUrl(dark) : '';
  img.dataset.logoLight = l;
  if (d) img.dataset.logoDark = d;
  else delete img.dataset.logoDark;
  img.onload = () => classifyProviderLogo(img);
  img.onerror = () => showProviderLogoFallback(img);
  img.src = _isDark() && d ? d : l;
}

/** Swap a failed image for the fallback stone, keeping its size class. */
export function showProviderLogoFallback(img) {
  if (!img || !img.parentNode) return;
  _rememberFailedLogo(img.getAttribute && img.getAttribute('src'));
  _rememberFailedLogo(img.dataset && img.dataset.logoLight);
  _rememberFailedLogo(img.dataset && img.dataset.logoDark);
  const cls = img.className || '';
  const holder = document.createElement('template');
  holder.innerHTML = fallbackLogoHtml(cls);
  const mark = holder.content.firstElementChild;
  if (mark) img.replaceWith(mark);
}

// The luminance cache is keyed by the resolved image URL: the same mark is
// painted on many rows, and the canvas read is only needed once per URL.
const _luminance = new Map();

function _measureLuminance(img) {
  const key = img.currentSrc || img.src;
  if (_luminance.has(key)) return _luminance.get(key);
  let value = null;
  try {
    const canvas = document.createElement('canvas');
    canvas.width = 24;
    canvas.height = 24;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, 24, 24);
    const data = ctx.getImageData(0, 0, 24, 24).data;
    const linear = (c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    let sum = 0;
    let weight = 0;
    for (let i = 0; i < data.length; i += 4) {
      const a = data[i + 3] / 255;
      if (a < 0.15) continue;
      const l = 0.2126 * linear(data[i] / 255)
        + 0.7152 * linear(data[i + 1] / 255)
        + 0.0722 * linear(data[i + 2] / 255);
      sum += l * a;
      weight += a;
    }
    value = weight > 0 ? sum / weight : null;
  } catch (_) {
    value = null;
  }
  _luminance.set(key, value);
  return value;
}

/** Add the contrast chip only when the mark would blend into the background.
 *
 *  Colourful or already-contrasting marks stay on the page background with no
 *  tile; a dark mark on dark mode gets a light chip, a light mark on light
 *  mode a dark chip.  A canvas read is same-origin because provider logos are
 *  served through `/admin/api/logo`; a failure leaves the image unadorned.
 */
export function classifyProviderLogo(img) {
  if (!img || !img.complete || !img.naturalWidth) return;
  img.classList.remove('logo-on-chip-light', 'logo-on-chip-dark');
  const luma = _measureLuminance(img);
  if (luma == null) return;
  if (_isDark()) {
    if (luma < 0.32) img.classList.add('logo-on-chip-light');
  } else if (luma > 0.62) {
    img.classList.add('logo-on-chip-dark');
  }
}

/** Re-apply the active mode's variant and contrast chip to rendered logos. */
export function refreshLogoVariants() {
  if (typeof document === 'undefined') return;
  document.querySelectorAll('img[data-logo-light]').forEach((img) => {
    const want = _isDark() && img.dataset.logoDark ? img.dataset.logoDark : img.dataset.logoLight;
    if (img.getAttribute('src') !== want) {
      img.classList.remove('logo-on-chip-light', 'logo-on-chip-dark');
      img.setAttribute('src', want);
    } else if (img.complete) {
      classifyProviderLogo(img);
    }
  });
}

if (typeof window !== 'undefined') {
  window.showProviderLogoFallback = showProviderLogoFallback;
  window.classifyProviderLogo = classifyProviderLogo;
  window.refreshLogoVariants = refreshLogoVariants;
}
