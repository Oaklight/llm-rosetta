import { createMDX } from 'fumadocs-mdx/next';
export default createMDX({macro:{include:['lib/source.ts']}})({env:{NEXT_PUBLIC_DOCS_LANG:process.env.DOCS_LANG||'en',NEXT_PUBLIC_DOCS_BASE_PATH:process.env.DOCS_BASE_PATH || ''},allowedDevOrigins:['127.0.0.1','localhost'],output:'export', trailingSlash:true, basePath:process.env.DOCS_BASE_PATH || '', images:{unoptimized:true}});
