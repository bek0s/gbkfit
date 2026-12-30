// The rail at the left edge. It has the sections of the Studio (see sections.ts), and the settings
// at its foot.
//
// A click on a section opens the screen that was last open in it, or its overview if there is none.
// On the screen of a piece, a click on its own section opens the overview that has the piece.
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
