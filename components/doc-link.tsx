import Link from 'next/link';
// Markdown links are authored relative to the source file (mkdocs semantics);
// resolve them against the file's directory so they work with directory URLs.
export function makeLink(dir: string) {
 return function A({href, ...props}: any) {
  if (typeof href !== 'string' || /^([a-z][a-z0-9+.-]*:|\/\/|#)/i.test(href)) return <a href={href} {...props}/>;
  const [pathPart, ...rest] = href.split(/(?=[#?])/);
  const hash = rest.join('');
  const abs = pathPart.startsWith('/') ? pathPart : new URL(pathPart, 'http://x/' + dir).pathname;
  const clean = abs.replace(/\/index\.md$|\.md$/, '/').replace(/\/?$/, '/');
  if (/\.(md|txt|json|png|svg|jpg|gif|zip)$/.test(abs) && !abs.endsWith('.md')) return <a href={(process.env.NEXT_PUBLIC_DOCS_BASE_PATH||'')+abs+hash} {...props}/>;
  return <Link href={clean + hash} {...props}/>;
 };
}
