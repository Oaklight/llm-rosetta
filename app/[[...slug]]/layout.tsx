import { Brand } from "../../components/brand";
import { Actions } from "../../components/appearance";
import navEn from "../../lib/nav-en.json";
import navZh from "../../lib/nav-zh.json";
import type { Root } from "fumadocs-core/page-tree";
import { DocsLayout } from 'fumadocs-ui/layouts/docs';
import { ZH } from '../../lib/lang';
export default function Layout({children}:{children:React.ReactNode}) {
 return <DocsLayout tree={(ZH?navZh:navEn) as Root} tabMode="top" nav={{title:<Brand/>,children:<Actions/>}} themeSwitch={{enabled:false}}>{children}</DocsLayout>;
}
