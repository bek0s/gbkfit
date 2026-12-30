// The index of a project (see the server's Project) as the page looks in
// it: its pieces by their folders, and one by its name.
import type { PieceFolder, PieceSummary, Project } from '@/shared/api/contract';
import { hasValues, SCREEN_FOLDERS } from './pieceKinds';

export interface ProjectIndex extends Omit<Project, 'pieces'> {
  // The names of the pieces of each folder, in order
  names: Record<string, string[]>;
  // What is said of a piece (undefined: the project has none of the name)
  pieceOf: (folder: string, name: string) => PieceSummary | undefined;
}

// (made once of each answer: every row of a table asks for it)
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

// The names that a new piece of a folder cannot have: also those of values
// that it would find
export const takenNames = (index: ProjectIndex | undefined, folder: PieceFolder): string[] =>
  index ? [...index.names[folder], ...(hasValues(folder) ? index.names.params : [])] : [];
