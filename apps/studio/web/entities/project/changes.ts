// What changed in a project between two readings of its index.
import type { PieceRef, Project } from '@/shared/api/contract';

export interface ProjectChanges {
  // Its blocks made or written since, and those gone (deleted, or renamed)
  written: PieceRef[];
  gone: PieceRef[];
}

export function changesOf(before: Project, now: Project): ProjectChanges {
  // (the file of each and when it was last written, as it is then)
  const filesOf = ({ pieces }: Project) =>
    new Map(pieces.map((piece) => [`${piece.folder}/${piece.name}`, piece]));
  const [old, current] = [filesOf(before), filesOf(now)];
  return {
    written: now.pieces.filter(({ folder, name, file, modified }) => {
      const was = old.get(`${folder}/${name}`);
      return was?.file !== file || was.modified !== modified;
    }),
    gone: before.pieces.filter(({ folder, name }) => !current.has(`${folder}/${name}`)),
  };
}
