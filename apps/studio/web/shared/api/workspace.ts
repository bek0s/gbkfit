// The folder that the server serves (see its /server): of projects, or
// itself a project. The page reads it before it starts (see main.tsx), as
// what it remembers of projects is of their folder: a server started in
// another one has the same address.
import { call } from './client';
import type { WorkspaceFolder } from './contract';

const read = async () => (await call('get', '/server')).workspace;

// (until the server says it, or if it does not)
let served: WorkspaceFolder = { folder: '', name: 'Workspace', is_project: false };

export async function loadWorkspace(): Promise<void> {
  served = await read().catch(() => served);
}

export const workspace = (): WorkspaceFolder => served;

// Whether the server serves another folder than as the page started (it
// was started again)
export async function servesAnother(): Promise<boolean> {
  return read().then(
    ({ folder }) => folder !== served.folder,
    () => false,
  );
}

// The key of what the page remembers of the projects of the folder (see
// lib/remember.ts)
export const ofWorkspace = (key: string): string => `${served.folder}:${key}`;
