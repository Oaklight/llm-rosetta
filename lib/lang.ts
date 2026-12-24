export const LANG: 'en'|'zh' = process.env.NEXT_PUBLIC_DOCS_LANG === 'zh' ? 'zh' : 'en';
export const BASE = process.env.NEXT_PUBLIC_DOCS_BASE_PATH || '';
export const ZH = LANG === 'zh';
// Each language is a separate Read the Docs project; the other one lives at this root.
export const OTHER_ROOT = ZH ? 'https://llm-rosetta.readthedocs.io/en/latest' : 'https://llm-rosetta-zh.readthedocs.io/zh-cn/latest';
