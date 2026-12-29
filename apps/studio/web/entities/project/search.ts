// What Go to searches while it is open (see frame/GoTo): opened from the
// bar, and from the lists that show only the first of what there is.
import { createStore, useStore } from '@/shared/lib/store';
import type { SectionKey } from './sections';

// All, what was opened last, the projects, or a section
export type Searched = 'all' | 'recent' | 'projects' | SectionKey;

// (null: Go to is closed)
const searched = createStore<Searched | null>(null);

export const search = searched.set;

export const useSearched = () => useStore(searched);
