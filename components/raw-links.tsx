import {existsSync} from 'node:fs';
import {join} from 'node:path';
import {FileText,Bot} from 'lucide-react';
export function RawLinks({slug,zh=false}:{slug?:string[],zh?:boolean}){
 const base=(process.env.NEXT_PUBLIC_DOCS_BASE_PATH||'')+(zh?'/zh-cn':'');
 const path=(slug||[]).join('/');
 const md=path?(existsSync(join(process.cwd(),'content',zh?'zh-cn':'docs',path,'index.md'))?path+'/index.md':path+'.md'):'index.md';
 return <div className="flex justify-end gap-3 text-xs text-fd-muted-foreground mb-3"><a className="inline-flex items-center gap-1 hover:text-fd-foreground" href={base+'/'+md}><FileText size={14}/>Markdown</a><a className="inline-flex items-center gap-1 hover:text-fd-foreground" href={base+'/llms.txt'}><Bot size={14}/>llms.txt</a></div>
}
