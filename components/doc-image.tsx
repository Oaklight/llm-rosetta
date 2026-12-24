export function DocImage({src,alt,...props}:any){
 const url=typeof src==='string'&&src.startsWith('/')?(process.env.NEXT_PUBLIC_DOCS_BASE_PATH||'')+src:src;
 const themed=typeof src==='string'&&/\/images\/(architecture|ir-formats|conversion-pipeline|streaming-pipeline|transport-boundary|provider-boundaries|extension-lifecycle|perf-[a-z]+)\.svg$/.test(src);
 if(!themed)return <img {...props} src={url} alt={alt}/>;
 return <span className="rosetta-diagram"><img {...props} src={url} alt={alt} className="dark:hidden"/><img {...props} src={url.replace(/\.svg$/,'-dark.svg')} alt={alt} className="hidden dark:block"/></span>;
}
