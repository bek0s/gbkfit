// The index of a project (see the server's Project) in a form that is quick to search: the names of
// the pieces by folder, and a piece by its name.
import type { PieceFolder, PieceSummary, Project } from '@/shared/api/contract';
import { hasValues, SCREEN_FOLDERS } from './pieceKinds';

export interface ProjectIndex extends Omit<Project, 'pieces'> {
  // The names of the pieces of each folder, in order
  names: Record<string, string[]>;
  // The summary of a piece; undefined if the project has no such piece
  pieceOf: (folder: string, name: string) => PieceSummary | undefined;
}

// The index is made once for each answer, because every row of a table uses it
const made = new WeakMap<Project, ProjectIndex>();

export function indexOf(project: Project): ProjectIndex {
  const index = made.get(project) ?? makeIndex(project);
  made.set(project, index);
  return index;
}

function makeIndex({ pieces, ...project }: Project): ProjectIndex {
  const names: Record<string, string[]> = Object.fromEntries(
    [...SCREEN_FOLDERS, 'params'].map((folder) => [folder, []]),
  );
  const byName = new Map<string, PieceSummary>();
  for (const piece of pieces) {
    names[piece.folder].push(piece.name);
    byName.set(`${piece.folder}/${piece.name}`, piece);
  }
  return { ...project, names, pieceOf: (folder, name) => byName.get(`${folder}/${name}`) };
}

// The names that a new piece of a folder cannot have. For a galaxy or a lens the names in params/
// count too, because the new piece would get their values.
export const takenNames = (index: ProjectIndex | undefined, folder: PieceFolder): string[] =>
  index ? [...index.names[folder], ...(hasValues(folder) ? index.names.params : [])] : [];
