// The memory of the page about the projects (see memory.ts), shared by all parts of the page and
// stored in the browser. Each part of it has its own key, for the workspace that the server serves.
import { ofWorkspace } from '@/shared/api/workspace';
import { recall, remember } from '@/shared/lib/remember';
import { createStore, useStore } from '@/shared/lib/store';
import { NOTHING, type Memory } from './memory';

const KEYS: Record<keyof Memory, string> = {
  project: 'project',
  projects: 'opened-projects',
  pieces: 'opened-pieces',
  places: 'left-at',
  renames: 'renamed',
};
const PARTS = Object.keys(KEYS) as (keyof Memory)[];

const memory = createStore(NOTHING);

// Read the memory from the browser. The workspace must be known (see api/workspace.ts).
export function recallMemory(): void {
  const parts = PARTS.map((part) => [part, recall(ofWorkspace(KEYS[part]), NOTHING[part])]);
  memory.set(Object.fromEntries(parts) as Memory);
}

export const memoryNow = memory.get;

export const useMemory = () => useStore(memory);

export function changeMemory(change: (memory: Memory) => Memory): void {
  const [before, next] = [memory.get(), change(memory.get())];
  for (const part of PARTS)
    if (next[part] !== before[part]) remember(ofWorkspace(KEYS[part]), next[part]);
  memory.set(next);
}
