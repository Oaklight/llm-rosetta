import { RawLinks } from "../../components/raw-links";
import { DocImage } from "../../components/doc-image";
import { source } from '../../lib/source';
import { DocsPage, DocsBody, DocsTitle, DocsDescription } from 'fumadocs-ui/layouts/docs/page';
import defaultMdxComponents from 'fumadocs-ui/mdx';
import { makeLink } from '../../components/doc-link';
import { notFound } from 'next/navigation';
export default async function Page({params}:{params:Promise<{slug?:string[]}>}) {
 const page=source.getPage((await params).slug); if(!page) notFound();
 const MDX=page.data.body;
 const dir=page.path.endsWith('index.md')?page.path.replace(/index\.md$/,''):page.path.replace(/[^/]*$/,'');
 return <DocsPage toc={page.data.toc}><RawLinks slug={(await params).slug}/><DocsTitle>{page.data.title}</DocsTitle><DocsDescription>{page.data.description}</DocsDescription><DocsBody><MDX components={{...defaultMdxComponents,img:DocImage,a:makeLink(dir)}}/></DocsBody></DocsPage>;
}
export function generateStaticParams(){return source.generateParams();}
export async function generateMetadata({params}:{params:Promise<{slug?:string[]}>}){
 const page=source.getPage((await params).slug); if(!page) notFound();
 const site='LLM-Rosetta';
 return {title:(page.url==='/'||page.url==='')?site+' — '+(page.data.title||''):page.data.title+' | '+site,description:page.data.description||undefined};
}
