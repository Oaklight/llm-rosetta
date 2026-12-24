import { Brand } from "../../components/brand";
import tree from "../../lib/nav-zh.json";
import type { Root } from "fumadocs-core/page-tree";
import { DocsLayout } from 'fumadocs-ui/layouts/docs';
import { source } from '../../lib/source-zh';
export default function Layout({children}:{children:React.ReactNode}) {
 return <DocsLayout tree={tree as Root} tabMode="top" nav={{title:<Brand/>}} themeSwitch={{enabled:false}}>{children}</DocsLayout>;
}
