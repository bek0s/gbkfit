// The rail: the sections of the Studio, down the left edge (see
// sections.ts), and the settings at its foot. A section opens where it was
// left (each keeps its place: a piece of it, or its overview), else at its
// overview; on a piece, its own section goes up to the overview that has
// the piece.
import clsx from 'clsx';
import { overviewOf, sectionOf } from '@/entities/location/navigation';
import { SECTION_KEYS, SECTIONS } from '@/entities/location/sections';
import { go, openSection, usePageLocation } from '@/entities/location/pageLocation';
import { SECTION_ICONS } from '@/features/pieces/pieceIcons';
import { SettingsIcon } from '@/shared/ui/icons/icons';
import styles from './Rail.module.css';

export function Rail({ onSettings }: { onSettings: () => void }) {
  const { project, screen } = usePageLocation();
  const current = sectionOf(screen);
  return (
    <nav className={styles.rail} aria-label="The sections of the Studio">
      {project !== null &&
        SECTION_KEYS.map((section) => (
          <button
            key={section}
            type="button"
            className={styles.item}
            aria-current={section === current ? 'page' : undefined}
            title={SECTIONS[section]}
            onClick={() =>
              section === current && screen.kind === 'piece'
                ? go(overviewOf(screen.folder))
                : openSection(section)
            }
          >
            {SECTION_ICONS[section]}
            <span>{SECTIONS[section]}</span>
          </button>
        ))}
      <button
        type="button"
        className={clsx(styles.item, styles.foot)}
        title="Settings"
        onClick={onSettings}
      >
        <SettingsIcon />
        <span>Settings</span>
      </button>
    </nav>
  );
}
