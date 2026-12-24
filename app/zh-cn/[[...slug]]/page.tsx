import { RawLinks } from "../../../components/raw-links";
import { DocImage } from "../../../components/doc-image";
import { source } from '../../../lib/source-zh';
import { DocsPage, DocsBody, DocsTitle, DocsDescription } from 'fumadocs-ui/layouts/docs/page';
import defaultMdxComponents from 'fumadocs-ui/mdx';
import { notFound } from 'next/navigation';
export default async function Page({params}:{params:Promise<{slug?:string[]}>}) {
 const page=source.getPage((await params).slug); if(!page) notFound();
 const MDX=page.data.body;
 return <DocsPage toc={page.data.toc}><RawLinks slug={(await params).slug} zh={true}/><DocsTitle>{page.data.title}</DocsTitle><DocsDescription>{page.data.description}</DocsDescription><DocsBody><MDX components={{...defaultMdxComponents,img:DocImage}}/></DocsBody></DocsPage>;
}
export function generateStaticParams(){return source.generateParams();}
