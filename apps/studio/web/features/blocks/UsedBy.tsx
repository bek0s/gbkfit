// The blocks of the project that name a block (e.g. the fits that pair a
// dataset with an observation, or the observations that have a PSF in
// their instrument), a section of the sheet of its screen; each opens from
// it.
import { openBlock } from '@/entities/location/place';
import { kindOf, type Block } from '@/entities/project/blockKinds';
import { useReferences } from '@/entities/project/queries';
import { NavItem } from '@/shared/ui/list/NavItem';
import { Section } from '@/shared/ui/sheet/Section';
import { Note } from '@/shared/ui/state/Note';

export function UsedBy({ project, folder, name }: Block & { project: string }) {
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
            note={kindOf(r.folder).one}
            onClick={() => openBlock(r.folder, r.name)}
          />
        ))
      )}
    </Section>
  );
}
