import { Appearance } from "../components/appearance";
import './global.css';
import { RootProvider } from 'fumadocs-ui/provider/next';
export default function Layout({children}:{children:React.ReactNode}) {
 return <html lang="en" suppressHydrationWarning><body><RootProvider>{children}<div className="rosetta-global-actions"><Appearance/></div></RootProvider></body></html>;
}
