// The difference between two versions of the index of a project.
import type { PieceRef, Project } from '@/shared/api/contract';

export interface ProjectChanges {
  // `written` has the pieces that are new or were saved again. `gone` has those that were deleted
  // or renamed.
  written: PieceRef[];
  gone: PieceRef[];
}

export function changesOf(before: Project, now: Project): ProjectChanges {
  // The file of each piece, and the time when it was last written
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
