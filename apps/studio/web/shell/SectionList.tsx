// The list of a section: its blocks only, in groups of one folder each
// (see sections.ts), with a box that filters them by name and a "+ New"
// that makes a new block (see Making): in the head of a list of one
// group, on each group of the others. Each block says what it is in a
// word, where that helps to tell them apart (a dataset its kind, an
// observation its data, a fit how its latest run went). Ctrl+B shows it
// beside the screen, as the list of the section on the stage, or hides
// it; it is as wide as its edge is dragged.
import { useEffect, useState, type KeyboardEvent as KeyEvent, type PointerEvent as DragEvent, type ReactNode } from 'react';
import type { components } from '../api/schema';
import { usePieceFolders, useProject, useSchema } from '../api/queries';
import { inSentence } from '../components/format';
import { titleOf, type Defs } from '../components/schema';
import { Button, Close, NavItem, TextField } from '../components/ui/basics';
import { useStudio } from '../studio';
import { useStart } from './Making';
import { sectionNamed, type Group as GroupInfo, type SectionKey } from './sections';

type ProjectInfo = components['schemas']['ProjectInfo'];

// The widths of the list (px): its least, its most, and as it starts
export const LIST_WIDTHS = { least: 180, most: 480, start: 248 };

// The blocks a group shows before 'show all'
const SHOWN = 12;

// Whether a section has a list (home has none)
export function hasList(key: SectionKey): boolean {
  return sectionNamed(key).groups.length > 0;
}

export function SectionList({ section: key, width, onWidth, onHide }: { section: SectionKey; width: number; onWidth: (width: number) => void; onHide: () => void }) {
  const { project, screen, go } = useStudio();
  const start = useStart();
  const section = sectionNamed(key);
  const [find, setFind] = useState('');
  const query = find.trim().toLowerCase();
  if (project === null) return null;
  const single = section.groups.length === 1 ? section.groups[0] : null;
  return (
    <nav className="list" aria-label={`The ${section.title.toLowerCase()} of the project`}>
      <div className="list-head">
        <button className="list-title" aria-current={screen.kind === 'section' ? 'page' : undefined} title="All, at a glance" onClick={() => go({ kind: 'section', key })}>
          {section.title}
        </button>
        {single && (
          <Button kind="small" title={`A new ${inSentence(single.kind)}`} onClick={() => start(single.folder)}>
            + New
          </Button>
        )}
        <Close label="Hide the list (Ctrl+B)" onClick={onHide} />
      </div>
      <div className="list-find">
        <TextField search value={find} placeholder="Find" label={`Find in the ${section.title.toLowerCase()}`} onChange={setFind} />
      </div>
      <div className="list-groups">
        {section.groups.map((group) => (
          <Group key={group.folder} project={project} group={group} find={query} titled={single === null} />
        ))}
      </div>
      <ListEdge width={width} onWidth={onWidth} />
    </nav>
  );
}

// The edge of the list, dragged (or moved by the arrow keys) to make
// it wider or narrower; a double click sets it back
function ListEdge({ width, onWidth }: { width: number; onWidth: (width: number) => void }) {
  const set = (next: number) => onWidth(Math.round(Math.min(LIST_WIDTHS.most, Math.max(LIST_WIDTHS.least, next))));
  const drag = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const [x0, w0] = [event.clientX, width];
    const move = (moved: PointerEvent) => set(w0 + moved.clientX - x0);
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      document.body.removeAttribute('data-resizing');
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
    document.body.setAttribute('data-resizing', '');
  };
  const keys = (event: KeyEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowLeft') set(width - 16);
    if (event.key === 'ArrowRight') set(width + 16);
  };
  return (
    <div
      className="list-edge"
      role="separator"
      aria-orientation="vertical"
      aria-label="The width of the list (drag, or the arrow keys)"
      aria-valuenow={width}
      aria-valuemin={LIST_WIDTHS.least}
      aria-valuemax={LIST_WIDTHS.most}
      tabIndex={0}
      onPointerDown={drag}
      onKeyDown={keys}
      onDoubleClick={() => set(LIST_WIDTHS.start)}
    />
  );
}

// A key held down with Ctrl (or Cmd) does something, anywhere on the page
export function useCtrlKey(key: string, act: () => void): void {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === key) {
        event.preventDefault();
        act();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [key, act]);
}

function Group({
  project,
  group,
  find,
  titled,
}: {
  project: string;
  group: GroupInfo;
  // The text to find (lower case; empty: all)
  find: string;
  // Whether it shows its title (a section of one group needs none)
  titled: boolean;
}) {
  const { screen, go } = useStudio();
  const start = useStart();
  const info = useProject(project);
  const defs = (useSchema().data as { $defs?: Defs } | undefined)?.$defs;
  const family = usePieceFolders().data?.find((folder) => folder.name === group.folder)?.family;
  const [all, setAll] = useState(false);
  const names = (info.data?.pieces[group.folder] ?? []).filter((name) => name.toLowerCase().includes(find));
  const shown = find || all ? names : names.slice(0, SHOWN);
  return (
    <div className="list-group">
      {titled && (
        <div className="list-group-head">
          <span>{group.title}</span>
          <Button
            kind="small"
            title={`A new ${inSentence(group.kind)}`}
            onClick={() => start(group.folder)}
          >
            + New
          </Button>
        </div>
      )}
      {shown.map((name) => (
        <div key={name} className="list-item">
          <NavItem
            label={name}
            mono
            right={info.data && detailOf(group.folder, name, info.data, defs, family)}
            active={screen.kind === 'block' && screen.folder === group.folder && screen.name === name}
            onClick={() => go({ kind: 'block', folder: group.folder, name })}
          />
        </div>
      ))}
      {info.data && shown.length === 0 && <p className="list-note">{find ? 'Nothing found' : `No ${inSentence(group.title)} yet`}</p>}
      {shown.length < names.length && (
        <div className="list-more">
          <Button kind="small" onClick={() => setAll(true)}>
            show all {names.length}
          </Button>
        </div>
      )}
    </div>
  );
}

// What a block of a list is, in a word or two (none where its name says
// enough): a member of a family (e.g. a PSF; see usePieceFolders) its
// type, a fit how its latest run went
export function detailOf(folder: string, name: string, info: ProjectInfo, defs: Defs | undefined, family: string | null | undefined): ReactNode {
  const type = info.types?.[folder]?.[name];
  if (family) return detail(type ? titleOf(defs, family, type) : null);
  if (folder === 'setups') {
    const status = info.latest?.[name];
    if (status === undefined) return null;
    const said = { complete: 'done', interrupted: '■ stopped', stopped: '■ stopped', running: '● running', failed: '✕ failed' }[status] ?? status;
    return detail(said, status);
  }
  return null;
}

function detail(text: string | null, state?: string): ReactNode {
  return text ? (
    <span className="list-detail" data-state={state}>
      {text}
    </span>
  ) : null;
}
