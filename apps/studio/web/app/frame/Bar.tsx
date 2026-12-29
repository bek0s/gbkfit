// The bar of the Studio, the same parts in the same places on every
// screen: at the left the logo (home), the project, and the path to what
// is shown: its section, and, of a block, a menu of those beside it, and
// its name (put there by its screen, see ScreenHead); in the middle back
// and forward, Go to and New; at the right the actions of the screen.
import type { ReactNode } from 'react';
import { titleOf, type Defs } from '@/entities/library/schema';
import { BLOCK_KINDS, foldersOf, type BlockFolder } from '@/entities/project/blockKinds';
import { overviewOf, sectionOf } from '@/entities/project/navigation';
import { SECTIONS } from '@/entities/project/sections';
import { go, usePlace, useProjectPath } from '@/entities/project/place';
import { BLOCK_ICONS } from '@/features/blocks/blockIcons';
import { NewMenu } from '@/features/blocks/NewBlock';
import { Slash } from '@/features/blocks/ScreenHead';
import type { components } from '@/shared/api/contract';
import { usePieceFolders, useProject, useSchema } from '@/shared/api/queries';
import { useEntries } from '@/shared/lib/entries';
import { inSentence } from '@/shared/lib/format';
import { Caret } from '@/shared/ui/button/buttons';
import { BackIcon, ForwardIcon, Logo } from '@/shared/ui/icons/icons';
import { DropMenu, type MenuEntry } from '@/shared/ui/overlay/overlays';
import { Place } from '@/shared/ui/slots';
import { GoToButton } from './GoTo';
import { ProjectMenu } from './ProjectMenu';

type ProjectInfo = components['schemas']['ProjectInfo'];

export function Bar() {
  const { project, screen } = usePlace();
  const { hasBefore, hasAfter } = useEntries();
  return (
    <header className="bar">
      <div className="bar-start">
        <button
          type="button"
          className="logo"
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
        <Place name="name" className="bar-name" />
      </div>
      <div className="bar-middle">
        {project !== null && (
          <div className="bar-arrows">
            <button
              type="button"
              className="bar-button bar-icon"
              title="Back"
              aria-label="Back"
              disabled={!hasBefore}
              onClick={() => window.history.back()}
            >
              <BackIcon />
            </button>
            <button
              type="button"
              className="bar-button bar-icon"
              title="Forward"
              aria-label="Forward"
              disabled={!hasAfter}
              onClick={() => window.history.forward()}
            >
              <ForwardIcon />
            </button>
          </div>
        )}
        <GoToButton />
        {project !== null && <NewMenu />}
      </div>
      <Place name="actions" className="bar-actions" />
    </header>
  );
}

// The title of the overview shown (the comparisons, of Compare)
function SectionTitle() {
  const { screen } = usePlace();
  const section = sectionOf(screen);
  const folders = foldersOf(section);
  return (
    <h1 className="bar-title">
      {folders.length === 1 ? BLOCK_KINDS[folders[0]].many : SECTIONS[section]}
    </h1>
  );
}

// The blocks beside the one shown (none: a new one), to go to: all of them
// at a glance, then each, with what it is in a word
function SiblingMenu({ folder, name }: { folder: BlockFolder; name?: string }) {
  const project = useProjectPath();
  const info = useProject(project).data;
  const defs = (useSchema().data as { $defs?: Defs } | undefined)?.$defs;
  const family = usePieceFolders().data?.find((each) => each.name === folder)?.family;
  const { many } = BLOCK_KINDS[folder];
  const names = info?.pieces[folder] ?? [];
  const entries: MenuEntry[] = [
    {
      label: `All ${inSentence(many)}`,
      picture: info && <span className="count">{names.length}</span>,
      onClick: () => go(overviewOf(folder)),
    },
    { line: true },
    ...names.map((each) => ({
      label: each,
      current: each === name,
      picture: info && detailOf(folder, each, info, defs, family),
      onClick: () => go({ kind: 'block', folder, name: each }),
    })),
  ];
  return (
    <DropMenu
      label={many}
      entries={entries}
      width={340}
      target={
        <button type="button" className="bar-button bar-section" title={many}>
          {BLOCK_ICONS[folder]}
          <span>{many}</span>
          <Caret />
        </button>
      }
    />
  );
}

// What a block of the menu is, in a word or two (none where its name says
// enough): a member of a family (e.g. a PSF; see usePieceFolders) its
// type, a fit how its latest run went
function detailOf(
  folder: BlockFolder,
  name: string,
  info: ProjectInfo,
  defs: Defs | undefined,
  family: string | null | undefined,
): ReactNode {
  const type = info.types?.[folder]?.[name];
  if (family) return detail(type ? titleOf(defs, family, type) : null);
  if (folder === 'setups') {
    const status = info.latest?.[name];
    if (status === undefined) return null;
    const said =
      {
        complete: 'done',
        interrupted: '■ stopped',
        stopped: '■ stopped',
        running: '● running',
        failed: '✕ failed',
      }[status] ?? status;
    return detail(said, status);
  }
  return null;
}

function detail(text: string | null, state?: string): ReactNode {
  return text ? (
    <span className="sibling-detail" data-state={state}>
      {text}
    </span>
  ) : null;
}
