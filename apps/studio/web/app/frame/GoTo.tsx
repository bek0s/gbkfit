// Go to (Ctrl+K): finds a block of the project, a screen or something to
// make by its name, under the titles of their groups; with nothing typed,
// the blocks opened last first. Arrows choose, Enter goes. It finds in
// what its tag says, before what is typed: the section it was opened in
// (its blocks and what makes them; the last line finds in all the
// project), what was opened last, or the projects of the workspace. The ×
// of the tag, or Backspace with nothing typed, lets the tag go. With no
// project open it finds projects alone.
import { Fragment, useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';
import { titleOf, type Defs } from '@/entities/library/schema';
import { projectName } from '@/entities/project/projects';
import { SECTION_KEYS, SECTIONS } from '@/entities/project/sections';
import { search, useSearched, type Searched } from '@/entities/project/search';
import { BLOCK_FOLDERS, BLOCK_KINDS } from '@/entities/project/blockKinds';
import { useMemory } from '@/entities/project/memoryStore';
import { sectionOf } from '@/entities/project/navigation';
import { go, openProject, openSection, usePlace } from '@/entities/project/place';
import { BLOCK_ICONS, SECTION_ICONS } from '@/features/blocks/blockIcons';
import { useStart } from '@/features/blocks/NewBlock';
import { usePieceFolders, useProject, useProjects, useSchema } from '@/shared/api/queries';
import { inSentence, when } from '@/shared/lib/format';
import { FindIcon, SettingsIcon } from '@/shared/ui/icons/icons';

interface Found {
  key: string;
  // The group it is shown in (e.g. 'Galaxies'; none: no heading)
  group?: string;
  icon?: ReactNode;
  title: string;
  // What it is, or when it was opened
  note?: string;
  // What it is found by too, not shown (e.g. its type in its file)
  also?: string;
  // The section it is of, or makes a block of (none: of all the Studio)
  section?: Searched;
  run: () => void;
  // Whether Go to stays open as it runs (e.g. as it finds elsewhere)
  stays?: boolean;
}

// The things Go to shows of a group (all, of what is typed), and of all
const PER_GROUP = 6;
const SHOWN = 40;

// The button of the bar that opens it
export function GoToButton() {
  const { project, screen } = usePlace();
  const start = useCallback(
    () => search(project === null ? 'projects' : tagOf(sectionOf(screen))),
    [project, screen],
  );
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        start();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [start]);
  const text = project === null ? 'Find a project' : 'Go to anything';
  return (
    <button type="button" className="goto" title={`${text} (Ctrl+K)`} onClick={start}>
      <FindIcon />
      <span>{text}</span>
      <kbd>Ctrl K</kbd>
    </button>
  );
}

// (a section that has blocks; home: all the project)
const tagOf = (section: Searched): Searched => (section === 'home' ? 'all' : section);

const titleOfTag = (tag: Searched): string =>
  tag === 'recent'
    ? 'Recent'
    : tag === 'projects'
      ? 'Projects'
      : tag === 'all'
        ? ''
        : SECTIONS[tag];

// Its window, while something is searched
export function GoTo({ onSettings }: { onSettings: () => void }) {
  const searched = useSearched();
  return searched && <Search tag={searched} onSettings={onSettings} />;
}

function Search({ tag, onSettings }: { tag: Searched; onSettings: () => void }) {
  const { project } = usePlace();
  const [text, setText] = useState('');
  const [chosen, setChosen] = useState(0);
  const query = text.trim().toLowerCase();
  const all = useFound(tag, onSettings);
  const matches = useMemo(() => {
    if (query)
      return all
        .filter((item) => !item.key.startsWith('recent/') || tag === 'recent')
        .filter((item) =>
          `${item.group ?? ''} ${item.title} ${item.note ?? ''} ${item.also ?? ''}`
            .toLowerCase()
            .includes(query),
        )
        .slice(0, SHOWN);
    if (tag === 'recent' || tag === 'projects') return all;
    const counts: Record<string, number> = {};
    return all
      .filter(({ group = '' }) => (counts[group] = (counts[group] ?? 0) + 1) <= PER_GROUP)
      .slice(0, SHOWN);
  }, [all, query, tag]);
  const fixed = project === null;
  const widen = () => {
    search('all');
    setChosen(0);
  };
  const tagged = tag !== 'all' && !fixed;
  const found: Found[] =
    tagged && query
      ? [
          ...matches,
          {
            key: 'widen',
            icon: <FindIcon />,
            title: `Search the whole project for “${text.trim()}”`,
            run: widen,
            stays: true,
          },
        ]
      : matches;
  const close = () => search(null);
  const run = (item: Found | undefined) => {
    if (!item) return;
    if (!item.stays) close();
    item.run();
  };
  const placeholder =
    tag === 'all'
      ? 'Go to anything'
      : tag === 'projects'
        ? 'Find a project'
        : `Find in ${inSentence(titleOfTag(tag))}`;
  return (
    <div role="presentation" className="goto-scrim" onMouseDown={close}>
      {/* oxlint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- a press keeps the focus of its field */}
      <div
        className="goto-box"
        role="dialog"
        aria-label="Go to"
        onMouseDown={(event) => {
          event.stopPropagation();
          // (the input keeps the focus)
          if (!(event.target instanceof HTMLInputElement)) event.preventDefault();
        }}
      >
        <div className="goto-field">
          {tag !== 'all' && (
            <span className="goto-tag">
              {titleOfTag(tag)}
              {!fixed && (
                <button
                  type="button"
                  aria-label="Search the whole project"
                  title="Search the whole project"
                  onClick={widen}
                >
                  ×
                </button>
              )}
            </span>
          )}
          <input
            autoFocus
            className="goto-input"
            value={text}
            placeholder={placeholder}
            aria-label="Go to"
            onChange={(event) => {
              setText(event.target.value);
              setChosen(0);
            }}
            onKeyDown={(event) => {
              if (event.key === 'Backspace' && text === '' && tagged) widen();
              if (event.key === 'Escape') close();
              if (event.key === 'ArrowDown') setChosen(Math.min(chosen + 1, found.length - 1));
              if (event.key === 'ArrowUp') setChosen(Math.max(chosen - 1, 0));
              if (event.key === 'Enter') run(found[chosen]);
            }}
          />
        </div>
        <div className="goto-list" role="listbox">
          {matches.length === 0 && (
            <p className="goto-none">
              {query
                ? 'Nothing by that name'
                : tag === 'projects'
                  ? 'No projects yet'
                  : 'Nothing yet'}
            </p>
          )}
          {found.map((item, i) => (
            <Fragment key={item.key}>
              {item.group && item.group !== found[i - 1]?.group && (
                <div className="goto-group" role="presentation">
                  {item.group}
                </div>
              )}
              <button
                type="button"
                role="option"
                aria-selected={i === chosen}
                ref={
                  i === chosen
                    ? (element) => element?.scrollIntoView({ block: 'nearest' })
                    : undefined
                }
                className="goto-item"
                onMouseMove={() => setChosen(i)}
                onClick={() => run(item)}
              >
                {item.icon}
                <b>{item.title}</b>
                {item.note && <span>{item.note}</span>}
              </button>
            </Fragment>
          ))}
        </div>
      </div>
    </div>
  );
}

// All that is found under a tag, in the order it is shown
function useFound(tag: Searched, onSettings: () => void): Found[] {
  const { project } = usePlace();
  const memory = useMemory();
  const start = useStart();
  const info = useProject(project).data;
  const projects = useProjects().data;
  const defs = useSchema().data?.$defs as Defs | undefined;
  const families = usePieceFolders().data;
  return useMemo<Found[]>(() => {
    if (tag === 'projects') {
      const opened = new Map(memory.projects.map(({ path, at }) => [path, at]));
      const paths = [...opened.keys(), ...(projects ?? []).filter((path) => !opened.has(path))];
      return paths.map((path) => {
        const at = opened.get(path);
        return {
          key: path,
          title: projectName(path),
          note: at && when(at),
          run: () => openProject(path),
        };
      });
    }
    const opened = project === null ? [] : (memory.blocks[project] ?? []);
    const lately = opened.flatMap(({ screen, at }) =>
      screen.kind === 'block' && (tag === 'recent' || tag === 'all' || sectionOf(screen) === tag)
        ? {
            key: `recent/${screen.folder}/${screen.name}`,
            group: tag === 'recent' ? undefined : 'Recent',
            icon: BLOCK_ICONS[screen.folder],
            title: screen.name,
            note: when(at),
            run: () => go(screen),
          }
        : [],
    );
    if (tag === 'recent') return lately;
    const blocks = BLOCK_FOLDERS.flatMap((folder) => {
      const { many, section } = BLOCK_KINDS[folder];
      const family = families?.find((each) => each.name === folder)?.family;
      return (info?.pieces[folder] ?? []).map((name) => {
        const type = info?.types?.[folder]?.[name] ?? undefined;
        return {
          key: `${folder}/${name}`,
          group: many,
          icon: BLOCK_ICONS[folder],
          title: name,
          note: type && family ? titleOf(defs, family, type) : undefined,
          also: type,
          section,
          run: () => go({ kind: 'block', folder, name }),
        };
      });
    });
    const screens = [
      ...SECTION_KEYS.map((key) => ({
        key: `section/${key}`,
        group: 'Screens',
        icon: SECTION_ICONS[key],
        title: SECTIONS[key],
        run: () => openSection(key),
      })),
      {
        key: 'settings',
        group: 'Screens',
        icon: <SettingsIcon />,
        title: 'Settings',
        run: onSettings,
      },
    ];
    const makes = BLOCK_FOLDERS.map((folder) => ({
      key: `new/${folder}`,
      group: 'Make',
      icon: BLOCK_ICONS[folder],
      title: `New ${inSentence(BLOCK_KINDS[folder].one)}`,
      section: BLOCK_KINDS[folder].section,
      run: () => start(folder),
    }));
    const found: Found[] = [...blocks, ...screens, ...makes];
    return [...lately, ...(tag === 'all' ? found : found.filter((item) => item.section === tag))];
  }, [tag, info, projects, defs, families, project, memory, start, onSettings]);
}
