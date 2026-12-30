// The pieces of the project that name a piece (e.g. the fits that pair a
// dataset with an observation, or the observations that have a PSF in
// their instrument), a section of the sheet of its screen; each opens from
// it.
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
