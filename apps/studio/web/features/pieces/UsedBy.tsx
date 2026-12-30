// The section of a sheet that lists the pieces that use this piece, e.g. the fits that use a
// dataset, or the observations that use a PSF. A click opens the piece.
import { openPiece } from '@/entities/location/pageLocation';
import { kindOfFolder, type PieceId } from '@/entities/project/pieceKinds';
import { useReferences } from '@/entities/project/queries';
import { NavItem } from '@/shared/ui/list/NavItem';
import { Section } from '@/shared/ui/sheet/Section';
import { Note } from '@/shared/ui/state/Note';

export function UsedBy({ project, folder, name }: PieceId & { project: string }) {
  const references = useReferences(project, folder, name);
  return (
    <Section id="used-by" title="Used by">
      {!references?.length ? (
        <Note>{references ? 'Nothing yet' : 'Reading…'}</Note>
      ) : (
        references.map((r) => (
          <NavItem
            key={`${r.folder}/${r.name}`}
            mono
            label={r.name}
            note={kindOfFolder(r.folder).one}
            onClick={() => openPiece(r.folder, r.name)}
          />
        ))
      )}
    </Section>
  );
}
