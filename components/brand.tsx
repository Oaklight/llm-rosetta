export function Logo({size=28,className=""}:{size?:number,className?:string}){
 const base=process.env.NEXT_PUBLIC_DOCS_BASE_PATH||'';
 return <span className={className} style={{display:'inline-block'}}><img src={base+'/brand/rosetta-light.svg'} width={size} height={size} alt="" className="dark:hidden"/><img src={base+'/brand/rosetta-dark.svg'} width={size} height={size} alt="" className="hidden dark:block"/></span>
}
export function Brand(){
 return <span data-rosetta-brand className="inline-flex shrink-0 items-center gap-2 whitespace-nowrap"><Logo className="shrink-0"/><span className="max-sm:sr-only">LLM-Rosetta</span></span>
}
