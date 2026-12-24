import { defineDocs } from 'fumadocs-mdx/macro';
import { loader } from 'fumadocs-core/source';
const docs=defineDocs({dir:'content/zh-cn',docs:{async:false}});
export const source=loader({baseUrl:'/zh-cn',source:docs.toFumadocsSource()});
