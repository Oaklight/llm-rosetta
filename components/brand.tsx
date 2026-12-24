export function Brand(){
 return <span data-rosetta-brand className="inline-flex items-center gap-2 whitespace-nowrap"><img src={(process.env.NEXT_PUBLIC_DOCS_BASE_PATH || '')+'/brand/rosetta.svg'} width={28} height={28} alt="" className="shrink-0"/><span>LLM-Rosetta</span></span>
}
