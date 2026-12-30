// The bar at the top of the Studio. It has the same parts in the same places on every screen.
//
// At the left are the logo, which leads to the home, the project and the path to the current
// screen. The path has the section and, on the screen of a piece, a menu of the other pieces and
// the name of the piece, which the screen puts there (see ScreenHead).
//
// In the middle are back and forward, Go to and New. At the right are the actions of the screen.
import type { ReactNode } from 'react';
import { useDefs, useLibrary } from '@/entities/library/queries';
import { titleOf, type Defs } from '@/entities/library/schema';
import { PIECE_KINDS, type ScreenFolder } from '@/entities/project/pieceKinds';
import { overviewOf, sectionOf } from '@/entities/location/navigation';
import type { ProjectIndex } from '@/entities/project/projectIndex';
import { useProject } from '@/entities/project/queries';
import { foldersOf, SECTIONS } from '@/entities/location/sections';
import { go, usePageLocation, useProjectPath } from '@/entities/location/pageLocation';
import { useLatestStates } from '@/entities/run/queries';
import { SIGNS } from '@/entities/run/states';
import { BarTitle } from '@/features/pieces/BarTitle';
import { PIECE_ICONS } from '@/features/pieces/pieceIcons';
import { NewMenu } from '@/features/pieces/NewPiece';
import { Slash } from '@/features/pieces/ScreenHead';
import type { AnyRun } from '@/shared/api/contract';
import { useEntries } from '@/shared/lib/entries';
import { inSentence } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { IconButton } from '@/shared/ui/button/IconButton';
import { BackIcon, ForwardIcon, Logo } from '@/shared/ui/icons/icons';
import { Caret } from '@/shared/ui/icons/signs';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Slot } from '@/shared/ui/slots';
import styles from './Bar.module.css';
import { GoToButton } from './GoTo';
import { ProjectMenu } from './ProjectMenu';

export function Bar() {
  const { project, screen } = usePageLocation();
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
            {screen.kind === 'piece' ? (
              <SiblingMenu folder={screen.folder} name={screen.name} />
            ) : screen.kind === 'new-dataset' ? (
              <SiblingMenu folder="datasets" />
            ) : (
              <SectionTitle />
            )}
          </>
        )}
        <Slot name="name" className={styles.name} />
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
      <Slot name="actions" className={styles.actions} />
    </header>
  );
}

// The title of an overview. That of Compare is the title of its only folder, the comparisons.
function SectionTitle() {
  const { screen } = usePageLocation();
  const section = sectionOf(screen);
  const folders = foldersOf(section);
  return (
    <BarTitle>{folders.length === 1 ? PIECE_KINDS[folders[0]].many : SECTIONS[section]}</BarTitle>
  );
}

// A menu of the pieces in the same folder as the current one. It starts with the overview of them
// all. Each piece has a word on what it is. `name` is undefined on the screen of a new piece.
function SiblingMenu({ folder, name }: { folder: ScreenFolder; name?: string }) {
  const project = useProjectPath();
  const info = useProject(project).data;
  const states = useLatestStates(project);
  const defs = useDefs();
  const family = useLibrary().data?.piece_folders.find((each) => each.folder === folder)?.family;
  const { many } = PIECE_KINDS[folder];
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
      picture: info && detailOf(folder, each, info, defs, family, states[each]),
      onClick: () => go({ kind: 'piece', folder, name: each }),
    })),
  ];
  return (
    <Menu
      label={many}
      entries={entries}
      width={340}
      target={
        <Button kind="bare" className={styles.section} title={many}>
          {PIECE_ICONS[folder]}
          <span>{many}</span>
          <Caret />
        </Button>
      }
    />
  );
}

// What a piece in the menu is, in a word or two. A member of a family of the library, e.g. a PSF,
// has its type, and a fit has the state of its latest run. Null if the name says enough.
function detailOf(
  folder: ScreenFolder,
  name: string,
  info: ProjectIndex,
  defs: Defs | undefined,
  family: string | null | undefined,
  latest: AnyRun['state'] | undefined,
): ReactNode {
  const type = info.pieceOf(folder, name)?.type;
  if (family) return detail(type ? titleOf(defs, family, type) : null);
  if (folder !== 'setups' || latest === undefined) return null;
  const { word, sign, state } = SIGNS[latest];
  return detail(`${state === 'complete' ? '' : `${sign} `}${word.toLowerCase()}`, state);
}

function detail(text: string | null, state?: string): ReactNode {
  return text ? (
    <span className={styles.detail} data-state={state}>
      {text}
    </span>
  ) : null;
}
