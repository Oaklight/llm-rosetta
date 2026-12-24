'use client';
import Link from 'next/link';
import {usePathname,useRouter} from 'next/navigation';
import {useEffect,useState} from 'react';
import {useTheme} from 'next-themes';
import {Moon,Sun,Languages} from 'lucide-react';
export function Appearance(){
 const path=usePathname() || '/';
 const router=useRouter();
 const zh=path==='/zh-cn'||path.startsWith('/zh-cn/');
 const target=zh?path.replace(/^\/zh-cn(?=\/|$)/,'/docs'):path==='/'?'/zh-cn/':path.replace(/^\/docs(?=\/|$)/,'/zh-cn');
 const {resolvedTheme,setTheme}=useTheme();
 const [ready,setReady]=useState(false);
 useEffect(()=>{setReady(true);document.documentElement.lang=zh?'zh-CN':'en';router.prefetch(target)},[target,zh,router]);
 return <div className="flex items-center gap-1">
 <a href="https://github.com/Oaklight/llm-rosetta" target="_blank" rel="noopener noreferrer" aria-label="GitHub" title="GitHub" className="inline-flex h-8 w-8 items-center justify-center rounded-md hover:bg-fd-accent"><svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 .75a11.25 11.25 0 0 0-3.56 21.92c.56.1.77-.24.77-.54v-2.1c-3.13.68-3.79-1.33-3.79-1.33-.51-1.3-1.25-1.65-1.25-1.65-1.02-.7.08-.69.08-.69 1.13.08 1.72 1.16 1.72 1.16 1 1.72 2.63 1.22 3.27.93.1-.73.39-1.22.71-1.5-2.5-.29-5.13-1.25-5.13-5.57 0-1.23.44-2.23 1.16-3.02-.12-.29-.5-1.43.11-2.98 0 0 .95-.3 3.09 1.15a10.8 10.8 0 0 1 5.63 0c2.15-1.45 3.09-1.15 3.09-1.15.62 1.55.23 2.69.12 2.98.72.79 1.15 1.79 1.15 3.02 0 4.33-2.63 5.28-5.14 5.56.4.35.76 1.04.76 2.1v3.09c0 .3.2.65.77.54A11.25 11.25 0 0 0 12 .75Z"/></svg></a>
 <Link href={target} prefetch={true} onClick={e=>{if(location.hash){e.preventDefault();router.push(target+location.hash)}}} className="inline-flex h-8 w-[76px] shrink-0 justify-center items-center gap-1 rounded-md px-2 text-sm hover:bg-fd-accent" aria-label={zh?'Switch to English':'切换至中文'}><Languages size={16}/>{zh?'EN':'中文'}</Link>
 <button type="button" className="inline-flex h-8 w-8 items-center justify-center rounded-md hover:bg-fd-accent" aria-label={zh?'切换明暗主题':'Toggle color theme'} onClick={()=>setTheme(resolvedTheme==='dark'?'light':'dark')}>{ready&&resolvedTheme==='dark'?<Sun size={17}/>:<Moon size={17}/>}</button>
 </div>
}
