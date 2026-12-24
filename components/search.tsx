'use client';
import { useStaticSearch } from 'fumadocs-core/search/client';
import { SearchDialog, SearchDialogClose, SearchDialogContent, SearchDialogHeader, SearchDialogIcon, SearchDialogInput, SearchDialogList, SearchDialogOverlay } from 'fumadocs-ui/components/dialog/search';
import type { SharedProps } from 'fumadocs-ui/contexts/search';
import { BASE } from '../lib/lang';
export default function Search(props: SharedProps) {
 const s = useStaticSearch({ from: BASE + '/search-index.json' });
 return <SearchDialog {...s} {...props}><SearchDialogOverlay/><SearchDialogContent><SearchDialogHeader><SearchDialogIcon/><SearchDialogInput/><SearchDialogClose/></SearchDialogHeader><SearchDialogList/></SearchDialogContent></SearchDialog>;
}
