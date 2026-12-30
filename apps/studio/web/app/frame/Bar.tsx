// The bar of the Studio, the same parts in the same places on every
// screen: at the left the logo (home), the project, and the path to what
// is shown: its section, and, of a block, a menu of those beside it, and
// its name (put there by its screen, see ScreenHead); in the middle back
// and forward, Go to and New; at the right the actions of the screen.
import type { ReactNode } from 'react';
import { useDefs, useLibrary } from '@/entities/library/queries';
import { titleOf, type Defs } from '@/entities/library/schema';
import { BLOCK_KINDS, type BlockFolder } from '@/entities/project/blockKinds';
import { overviewOf, sectionOf } from '@/entities/location/navigation';
import type { ProjectIndex } from '@/entities/project/projectIndex';
import { useProject } from '@/entities/project/queries';
import { foldersOf, SECTIONS } from '@/entities/location/sections';
import { go, usePlace, useProjectPath } from '@/entities/location/place';
import { useRuns } from '@/entities/run/queries';
import { BarTitle } from '@/features/blocks/BarTitle';
import { BLOCK_ICONS } from '@/features/blocks/blockIcons';
import { NewMenu } from '@/features/blocks/NewBlock';
import { Slash } from '@/features/blocks/ScreenHead';
import type { AnyRun } from '@/shared/api/contract';
import { useEntries } from '@/shared/lib/entries';
import { inSentence } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { IconButton } from '@/shared/ui/button/IconButton';
import { BackIcon, ForwardIcon, Logo } from '@/shared/ui/icons/icons';
import { Caret } from '@/shared/ui/icons/signs';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Place } from '@/shared/ui/slots';
import styles from './Bar.module.css';
import { GoToButton } from './GoTo';
import { ProjectMenu } from './ProjectMenu';

export function Bar() {
  const { project, screen } = usePlace();
  const { hasBefore, hasAfter } = useEntries();
  return (
    <header className={styles.bar}>
      <div className={styles.start}>
        <button
          type="button"
          className={styles.logo}
          title="GBKFIT Studio"
          aria-label="Home"
          onClick={() => go({ kind: 'home' })}
        >
          <Logo />
        </button>
        <ProjectMenu />
        {project !== null && screen.kind !== 'home' && (
          <>
            <Slash />
            {screen.kind === 'block' ? (
              <SiblingMenu folder={screen.folder} name={screen.name} />
            ) : screen.kind === 'new-dataset' ? (
              <SiblingMenu folder="datasets" />
            ) : (
              <SectionTitle />
            )}
          </>
        )}
        <Place name="name" className={styles.name} />
      </div>
      <div className={styles.middle}>
        {project !== null && (
          <div className={styles.arrows}>
            <IconButton label="Back" disabled={!hasBefore} onClick={() => window.history.back()}>
              <BackIcon />
            </IconButton>
            <IconButton
              label="Forward"
              disabled={!hasAfter}
              onClick={() => window.history.forward()}
            >
              <ForwardIcon />
            </IconButton>
          </div>
        )}
        <GoToButton />
        {project !== null && <NewMenu />}
      </div>
      <Place name="actions" className={styles.actions} />
    </header>
  );
}

// The title of the overview shown (the comparisons, of Compare)
function SectionTitle() {
  const { screen } = usePlace();
  const section = sectionOf(screen);
  const folders = foldersOf(section);
  return (
    <BarTitle>{folders.length === 1 ? BLOCK_KINDS[folders[0]].many : SECTIONS[section]}</BarTitle>
  );
}

// The blocks beside the one shown (none: a new one), to go to: all of them
// at a glance, then each, with what it is in a word
function SiblingMenu({ folder, name }: { folder: BlockFolder; name?: string }) {
  const project = useProjectPath();
  const info = useProject(project).data;
  const runs = useRuns(project);
  const defs = useDefs();
  const family = useLibrary().data?.piece_folders.find((each) => each.folder === folder)?.family;
  const { many } = BLOCK_KINDS[folder];
  const names = info?.names[folder] ?? [];
  const entries: MenuEntry[] = [
    {
      label: `All ${inSentence(many)}`,
      picture: info && <span className={styles.count}>{names.length}</span>,
      onClick: () => go(overviewOf(folder)),
    },
    { line: true },
    ...names.map((each) => ({
      label: each,
      current: each === name,
      picture: info && detailOf(folder, each, info, defs, family, runs),
      onClick: () => go({ kind: 'block', folder, name: each }),
    })),
  ];
  return (
    <Menu
      label={many}
      entries={entries}
      width={340}
      target={
        <Button kind="bare" className={styles.section} title={many}>
          {BLOCK_ICONS[folder]}
          <span>{many}</span>
          <Caret />
        </Button>
      }
    />
  );
}

// What a block of the menu is, in a word or two (none where its name says
// enough): a member of a family (e.g. a PSF; see useLibrary) its
// type, a fit how its latest run went
function detailOf(
  folder: BlockFolder,
  name: string,
  info: ProjectIndex,
  defs: Defs | undefined,
  family: string | null | undefined,
  runs: AnyRun[] | undefined,
): ReactNode {
  const type = info.pieceOf(folder, name)?.type;
  if (family) return detail(type ? titleOf(defs, family, type) : null);
  if (folder === 'setups') {
    const latest = runs?.findLast(({ setup, state }) => setup === name && state in LATEST);
    return latest ? detail(...LATEST[latest.state]!) : null;
  }
  return null;
}

// How the latest run of a fit went, in a word, and how it looks (of one
// that waits nothing is said: the one before it is)
const LATEST: Partial<Record<AnyRun['state'], [word: string, look: string]>> = {
  complete: ['done', 'complete'],
  paused: ['❚❚ paused', 'paused'],
  stopped: ['■ stopped', 'stopped'],
  starting: ['● running', 'running'],
  running: ['● running', 'running'],
  stopping: ['● running', 'running'],
  failed: ['✕ failed', 'failed'],
  unreadable: ['✕ unreadable', 'failed'],
};

function detail(text: string | null, state?: string): ReactNode {
  return text ? (
    <span className={styles.detail} data-state={state}>
      {text}
    </span>
  ) : null;
}
