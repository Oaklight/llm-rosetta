import {existsSync} from 'node:fs';
import {join} from 'node:path';
import {FileText,Bot} from 'lucide-react';
import {BASE} from '../lib/lang';
export function RawLinks({slug}:{slug?:string[]}){
 const path=(slug||[]).join('/');
 const dir='current';
 const md=path?(existsSync(join(process.cwd(),'content',dir,path,'index.md'))?path+'/index.md':path+'.md'):'index.md';
 return <div className="flex justify-end gap-3 text-xs text-fd-muted-foreground mb-3"><a className="inline-flex items-center gap-1 hover:text-fd-foreground" href={BASE+'/'+md}><FileText size={14}/>Markdown</a><a className="inline-flex items-center gap-1 hover:text-fd-foreground" href={BASE+'/llms.txt'}><Bot size={14}/>llms.txt</a></div>
}
