// The bar of the Studio, the same parts in the same places on every
// screen: at the left the logo (home), the project, and the path to what
// is shown: its section, and, of a block, a menu of those beside it, and
// its name (put there by its screen, see ScreenHead); in the middle back
// and forward, Go to and New; at the right the actions of the screen.
import type { ReactNode } from 'react';
import { usePieceFolders, useProject, useSchema } from '../api/queries';
import { inSentence } from '../components/format';
import { BackIcon, ForwardIcon, Logo } from '../components/icons';
import type { Defs } from '../components/schema';
import { Caret } from '../components/ui/basics';
import { DropMenu, type MenuEntry } from '../components/ui/overlays';
import { Place } from '../components/ui/places';
import { useStudio } from '../studio';
import { BLOCK_ICONS } from './blockIcons';
import { GoToButton } from './GoTo';
import { NewMenu } from './Making';
import { overviewOf } from './navigation';
import { ProjectMenu } from './ProjectMenu';
import { detailOf } from './SectionList';
import { groupOf, sectionNamed, sectionOf } from './sections';

export function Bar() {
  const { project, screen, go, canGoBack, canGoForward } = useStudio();
  return (
    <header className="bar">
      <div className="bar-start">
        <button type="button" className="logo" title="GBKFIT Studio" aria-label="Home" onClick={() => go({ kind: 'home' })}>
          <Logo />
        </button>
        <ProjectMenu />
        {project !== null && screen.kind !== 'home' && (
          <>
            <Slash />
            {screen.kind === 'block' ? <SiblingMenu folder={screen.folder} name={screen.name} /> : screen.kind === 'new-dataset' ? <SiblingMenu folder="datasets" /> : <SectionTitle />}
          </>
        )}
        <Place name="name" className="bar-name" />
      </div>
      <div className="bar-middle">
        {project !== null && (
          <div className="bar-arrows">
            <button type="button" className="bar-button bar-icon" title="Back" aria-label="Back" disabled={!canGoBack} onClick={() => window.history.back()}>
              <BackIcon />
            </button>
            <button type="button" className="bar-button bar-icon" title="Forward" aria-label="Forward" disabled={!canGoForward} onClick={() => window.history.forward()}>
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

// Between two steps of the path
export function Slash() {
  return (
    <i className="bar-slash" aria-hidden="true">
      /
    </i>
  );
}

// The title of the overview shown (the comparisons, of Compare)
function SectionTitle() {
  const { screen } = useStudio();
  const { title, groups } = sectionNamed(sectionOf(screen));
  return <h1 className="bar-title">{groups.length === 1 ? groups[0].title : title}</h1>;
}

// The blocks beside the one shown (none: a new one), to go to: all of them
// at a glance, then each, with what it is in a word
function SiblingMenu({ folder, name }: { folder: string; name?: string }) {
  const { project, go } = useStudio();
  const info = useProject(project).data;
  const defs = (useSchema().data as { $defs?: Defs } | undefined)?.$defs;
  const family = usePieceFolders().data?.find((each) => each.name === folder)?.family;
  const group = groupOf(folder);
  if (group === undefined) return null;
  const names = info?.pieces[folder] ?? [];
  const entries: MenuEntry[] = [
    { label: `All ${inSentence(group.title)}`, picture: info && <span className="count">{names.length}</span>, onClick: () => go(overviewOf(folder)) },
    { line: true },
    ...names.map((each) => ({
      label: each,
      current: each === name,
      picture: info && (detailOf(folder, each, info, defs, family) as ReactNode),
      onClick: () => go({ kind: 'block', folder, name: each }),
    })),
  ];
  return (
    <DropMenu
      label={group.title}
      entries={entries}
      width={280}
      target={
        <button type="button" className="bar-button bar-section" title={group.title}>
          {BLOCK_ICONS[folder]}
          <span>{group.title}</span>
          <Caret />
        </button>
      }
    />
  );
}
