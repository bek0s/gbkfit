// What the page remembers of the projects (see memory.ts), as the parts of
// the page share it, and as this browser keeps it: of the workspace that the
// server serves, each part under a key of its own.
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

// Read it, once the workspace is known (see api/workspace.ts)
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
