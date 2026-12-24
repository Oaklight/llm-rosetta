import { defineDocs } from 'fumadocs-mdx/macro';
import { loader } from 'fumadocs-core/source';
const docs=defineDocs({dir:'content/current',docs:{async:false}});
export const source=loader({baseUrl:'/',source:docs.toFumadocsSource()});
