import { source } from '../../lib/source';
import { createFromSource } from 'fumadocs-core/search/server';
export const revalidate = false;
export const { staticGET: GET } = createFromSource(source, {language: process.env.NEXT_PUBLIC_DOCS_LANG === 'zh' ? undefined : 'english'});
