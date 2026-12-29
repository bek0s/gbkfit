// The rail: the sections of the Studio, down the left edge (see
// sections.ts), and the settings at its foot. A section opens where it was
// left (each keeps its place: a block of it, or its overview), else at its
// overview; on a block, its own section goes up to the overview that has
// the block.
import { overviewOf } from '@/entities/project/navigation';
import { SECTIONS, sectionOf, type Section, type SectionKey } from '@/entities/project/sections';
import { useStudio } from '@/entities/project/studio';
import { SECTION_ICONS } from '@/features/blocks/blockIcons';
import { SettingsIcon } from '@/shared/ui/icons/icons';

export function Rail({ onSettings }: { onSettings: () => void }) {
  const { project, screen, go } = useStudio();
  const current = sectionOf(screen);
  const open = useOpenSection();
  return (
    <nav className="rail" aria-label="The sections of the Studio">
      {project !== null &&
        SECTIONS.map((section: Section) => (
          <button
            key={section.key}
            type="button"
            className="rail-item"
            aria-current={section.key === current ? 'page' : undefined}
            title={section.title}
            onClick={() =>
              section.key === current && screen.kind === 'block'
                ? go(overviewOf(screen.folder))
                : open(section.key)
            }
          >
            {SECTION_ICONS[section.key]}
            <span>{section.title}</span>
          </button>
        ))}
      <button type="button" className="rail-item rail-foot" title="Settings" onClick={onSettings}>
        <SettingsIcon />
        <span>Settings</span>
      </button>
    </nav>
  );
}

// Open a section: home at once; another where it was left, else at its
// overview
export function useOpenSection(): (key: SectionKey) => void {
  const { places, go } = useStudio();
  return (key) => go(key === 'home' ? { kind: 'home' } : (places[key] ?? { kind: 'section', key }));
}
