import './global.css';
import { RootProvider } from 'fumadocs-ui/provider/next';
import SearchDialog from '../components/search';
import { ZH } from '../lib/lang';
import { Actions } from '../components/appearance';
export default function Layout({children}:{children:React.ReactNode}) {
 return <html lang={ZH?'zh-CN':'en'} suppressHydrationWarning><body><RootProvider search={{SearchDialog}}>{children}<div className="rosetta-global-actions"><Actions/></div></RootProvider></body></html>;
}
