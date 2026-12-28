// The folder that the server serves (see its /workspace): of projects, or
// itself a project. The page reads it before it starts (see main.tsx), as
// what it remembers of projects is of their folder: a server started in
// another one has the same address.
import { api, data } from './client';
import type { components } from './schema';

type Workspace = components['schemas']['WorkspaceInfo'];

const read = () => data(api.GET('/api/v1/workspace'));

// (until the server says it, or if it does not)
let served: Workspace = { folder: '', name: 'Workspace', is_project: false };

export async function loadWorkspace(): Promise<void> {
  served = await read().catch(() => served);
}

export const workspace = (): Workspace => served;

// Whether the server serves another folder than as the page started (it
// was started again)
export async function servesAnother(): Promise<boolean> {
  return read().then(
    ({ folder }) => folder !== served.folder,
    () => false,
  );
}

// The key of what the page remembers of the projects of the folder (see
// components/remember.ts)
export const ofWorkspace = (key: string): string => `${served.folder}:${key}`;
