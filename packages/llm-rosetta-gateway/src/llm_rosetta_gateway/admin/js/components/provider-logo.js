/** provider-logo.js — shared provider logo markup with the Rosetta Stone fallback.
 *
 *  Provider logos are optional and may fail to load (a missing file, a broken
 *  URL, an unreachable remote image).  Every provider surface uses the same
 *  neutral stone silhouette as the fallback so a missing logo never leaves an
 *  empty hole or a misleading initial.  The silhouette is the console brand
 *  mark, in the current text colour.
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

/** An image for *src*, or the fallback stone when the source is empty. */
export function logoMarkup(src, cls = '') {
  if (!src) return fallbackLogoHtml(cls);
  return `<img class="${esc(cls)}" src="${esc(logoUrl(src))}" alt=""`
    + ' onerror="window.showProviderLogoFallback&&window.showProviderLogoFallback(this)">';
}

/** Swap a failed image for the fallback stone, keeping its size class. */
export function showProviderLogoFallback(img) {
  if (!img || !img.parentNode) return;
  const cls = img.className || '';
  const holder = document.createElement('template');
  holder.innerHTML = fallbackLogoHtml(cls);
  const mark = holder.content.firstElementChild;
  if (mark) img.replaceWith(mark);
}

if (typeof window !== 'undefined') window.showProviderLogoFallback = showProviderLogoFallback;
