import { defineDocs } from 'fumadocs-mdx/macro';
import { loader } from 'fumadocs-core/source';
const docs=defineDocs({dir:'content/docs',docs:{async:false}});
export const source=loader({baseUrl:'/docs',source:docs.toFumadocsSource()});
