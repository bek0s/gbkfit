// What the search "Go to" searches while it is open (see frame/GoTo). It opens from the bar at the
// top, and from lists that show only their first entries.
import { createStore, useStore } from '@/shared/lib/store';
import type { SectionKey } from './sections';

// Everything, the recent pieces, the projects, or one section
export type Searched = 'all' | 'recent' | 'projects' | SectionKey;

// null while the search is closed
const searched = createStore<Searched | null>(null);

export const search = searched.set;

export const useSearched = () => useStore(searched);
