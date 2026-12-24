import { DocImage } from "../components/doc-image";
import { Brand, Logo } from "../components/brand";
import Link from 'next/link';
import { HomeLayout } from 'fumadocs-ui/layouts/home';
export default function Home(){
 const base=process.env.NEXT_PUBLIC_DOCS_BASE_PATH || '';
 return <HomeLayout nav={{enabled:false}} searchToggle={{enabled:false}} themeSwitch={{enabled:false}}>
 <main className="rosetta-landing mx-auto w-full max-w-5xl px-6 pt-24 pb-16 md:pt-28">
 <div className="flex items-center gap-5 md:gap-6"><Logo size={88} className="w-16 h-16 md:w-[88px] md:h-[88px] shrink-0"/><h1 className="text-4xl md:text-6xl font-semibold tracking-tight">LLM-Rosetta</h1></div>
 <p className="mt-6 text-2xl md:text-3xl">Making AI APIs interoperable.</p>
 <p className="mt-4 max-w-2xl text-base md:text-lg leading-relaxed text-fd-muted-foreground">An open-source Python library and self-hosted gateway for cross-format conversion, provider integration, and model access.</p>
 <div className="my-7 flex flex-wrap gap-3">{[['Library quickstart','library-quickstart'],['Gateway quickstart','gateway-quickstart'],['Download','downloads']].map(([title,path])=><Link key={path} className="rounded-lg border px-4 py-2 text-sm font-medium hover:bg-fd-accent" href={'/docs/getting-started/'+path+'/'}>{title}</Link>)}</div>
 <div className="my-10"><DocImage src="/assets/en/images/architecture.svg" alt="LLM-Rosetta architecture"/></div>
 <h2 className="text-2xl font-semibold">Choose how to use Rosetta</h2>
 <div className="mt-5 grid gap-4 md:grid-cols-2">{[{title:'Python library',desc:'Convert API payloads without making a network request. Keep your existing HTTP client or SDK.',cmd:'pip install llm-rosetta',url:'library-quickstart'},{title:'HTTP gateway',desc:'Connect coding agents, SDKs and other HTTP clients to configured upstream providers. The gateway handles conversion, routing and credentials.',cmd:'pip install llm-rosetta-gateway\nllm-rosetta-gateway init',url:'gateway-quickstart'}].map(x=><section key={x.title} className="rounded-xl border p-6"><div className="flex flex-wrap items-center justify-between gap-2"><h3 className="font-semibold">{x.title}</h3><a href={'https://pypi.org/project/'+(x.url==='library-quickstart'?'llm-rosetta':'llm-rosetta-gateway')+'/'}><img alt="Latest PyPI version" src={'https://img.shields.io/pypi/v/'+(x.url==='library-quickstart'?'llm-rosetta':'llm-rosetta-gateway')+'?label=PyPI&color=087d59&labelColor=374151&style=flat'}/></a></div><p className="my-3 text-sm text-fd-muted-foreground">{x.desc}</p><pre className="overflow-auto rounded bg-fd-muted p-3 text-sm">{x.cmd}</pre><Link className="mt-4 inline-block underline" href={'/docs/getting-started/'+x.url+'/'}>Quickstart</Link></section>)}</div>
 <h2 className="mt-12 text-2xl font-semibold">Supported APIs</h2>
 <div className="mt-4 divide-y">{[['Text generation','OpenAI Chat Completions, Responses, Anthropic Messages, Google Generate Content and Interactions','api-standards'],['Embeddings','OpenAI, Cohere, Jina, Voyage, Google, MiniMax','embedding-formats'],['Rerank','Jina, Cohere, Voyage','rerank-formats'],['Decisions','SystemOne, OpenAI Decisions','decision-formats']].map(([title,desc,url])=><div key={title} className="py-4"><Link className="font-medium underline" href={'/docs/guide/'+url+'/'}>{title}</Link><p className="mt-1 text-sm text-fd-muted-foreground">{desc}</p></div>)}</div>
 <h2 className="mt-10 text-2xl font-semibold">How conversion works</h2><p className="mt-3">Each API format has a converter to and from a shared intermediate representation (IR). Provider shims handle vendor-specific differences. The library and gateway use the same conversion code.</p>
 <div className="mt-5 flex flex-wrap gap-5 text-sm underline"><Link href="/docs/guide/concepts/">Core concepts</Link><Link href="/docs/api/">API reference</Link><Link href="/docs/guide/providers/">Provider catalogue</Link><Link href="/docs/changelog/">Changelog</Link><a href="https://pypi.org/project/llm-rosetta/">PyPI</a><a href="https://arxiv.org/abs/2604.09360">Paper</a><a href="https://opensource.org/licenses/MIT">MIT License</a></div>
 </main></HomeLayout>
}
