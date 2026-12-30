// The folder that the server serves. It is a folder of projects or a project itself. The page asks
// for the folder before it starts (see main.tsx), because servers of different folders can have the
// same address, and what the page remembers of projects belongs to one folder.
import { call } from './client';
import type { WorkspaceFolder } from './contract';

const read = async () => (await call('get', '/server')).workspace;

// Used until the server has answered, and if it does not answer
let served: WorkspaceFolder = { path: '', name: 'Workspace', is_project: false };

export async function loadWorkspace(): Promise<void> {
  served = await read().catch(() => served);
}

export const workspace = (): WorkspaceFolder => served;

// A key for a value that the page remembers for the projects of this folder only (see
// lib/remember.ts)
export const ofWorkspace = (key: string): string => `${served.path}:${key}`;
