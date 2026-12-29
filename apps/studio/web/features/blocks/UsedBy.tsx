// The blocks of the project that name a block (e.g. the fits that pair a
// dataset with an observation, or the observations that have a PSF in
// their instrument), a section of the sheet of its screen; each opens from
// it.
import { kindOf } from '@/entities/project/sections';
import { useStudio } from '@/entities/project/studio';
import { useReferences } from '@/shared/api/queries';
import { NavItem } from '@/shared/ui/button/buttons';
import { Section } from '@/shared/ui/sheet/section';

export function UsedBy({ path }: { path: string }) {
  const { go } = useStudio();
  const references = useReferences(path).data;
  return (
    <Section id="used-by" title="Used by">
      {!references?.length ? (
        <p className="note">{references ? 'Nothing yet' : 'Reading…'}</p>
      ) : (
        references.map((r) => (
          <NavItem
            key={`${r.folder}/${r.name}`}
            mono
            label={r.name}
            right={<small>{kindOf(r.folder)}</small>}
            onClick={() => go({ kind: 'block', folder: r.folder, name: r.name })}
          />
        ))
      )}
    </Section>
  );
}
