// Go to (Ctrl+K) finds pieces of the project, screens and things to make by their names. They are
// listed in groups. If nothing is typed, the pieces that were opened last come first. The arrow
// keys choose, and Enter goes.
//
// A tag before the text says where Go to searches: in the section that it was opened in, in what
// was opened last, or in the projects of the workspace. The last line of a section searches the
// whole project instead. The × of the tag removes it, as does Backspace if nothing is typed.
//
// If no project is open, Go to finds only projects.
import { useFocusTrap } from '@mantine/hooks';
import { useId, useMemo, useRef, useState, type ReactNode } from 'react';
import { useDefs, useLibrary } from '@/entities/library/queries';
import { titleOf } from '@/entities/library/schema';
import { projectName } from '@/entities/project/projects';
import { useProject, useProjects } from '@/entities/project/queries';
import { SECTION_KEYS, SECTION_OF, SECTIONS } from '@/entities/location/sections';
import { search, useSearched, type Searched } from '@/entities/location/search';
import { SCREEN_FOLDERS, PIECE_KINDS } from '@/entities/project/pieceKinds';
import { useMemory } from '@/entities/location/memoryStore';
import { sectionOf } from '@/entities/location/navigation';
import { go, openProject, openSection, usePageLocation } from '@/entities/location/pageLocation';
import { PIECE_ICONS, SECTION_ICONS } from '@/features/pieces/pieceIcons';
import { useStart } from '@/features/pieces/NewPiece';
import { inSentence, when } from '@/shared/lib/format';
import { useControlKeys } from '@/shared/ui/hooks/keys';
import { useFocusBack } from '@/shared/ui/hooks/useFocusBack';
import { FindIcon, SettingsIcon } from '@/shared/ui/icons/icons';
import styles from './GoTo.module.css';

interface Found {
  key: string;
  // The title of its group, e.g. 'Galaxies'. A group without a title has no heading.
  group?: string;
  icon?: ReactNode;
  title: string;
  // What it is, or when it was opened
  note?: string;
  // More text that the search looks at but that is not shown, e.g. its type in the file
  also?: string;
  // The section that it belongs to or makes a piece of. Undefined if it belongs to the whole
  // Studio.
  section?: Searched;
  run: () => void;
  // Whether Go to stays open after it runs, e.g. if it searches elsewhere
  stays?: boolean;
}

// The most entries in a group while nothing is typed, and in all
const PER_GROUP = 6;
const SHOWN = 40;

// The button of the bar that opens Go to
export function GoToButton() {
  const { project, screen } = usePageLocation();
  const start = () => search(project === null ? 'projects' : tagOf(sectionOf(screen)));
  useControlKeys((key) => {
    if (key !== 'k') return false;
    start();
    return true;
  });
  const text = project === null ? 'Find a project' : 'Go to anything';
  return (
    <button type="button" className={styles.start} title={`${text} (Ctrl+K)`} onClick={start}>
      <FindIcon />
      <span>{text}</span>
      <kbd>Ctrl K</kbd>
    </button>
  );
}

// The home has no pieces, so its tag is that of the whole project
const tagOf = (section: Searched): Searched => (section === 'home' ? 'all' : section);

const titleOfTag = (tag: Searched): string =>
  tag === 'recent'
    ? 'Recent'
    : tag === 'projects'
      ? 'Projects'
      : tag === 'all'
        ? ''
        : SECTIONS[tag];

// The dialog of Go to. It is there while something is searched.
export function GoTo({ onSettings }: { onSettings: () => void }) {
  const searched = useSearched();
  return searched && <Search tag={searched} onSettings={onSettings} />;
}

function Search({ tag, onSettings }: { tag: Searched; onSettings: () => void }) {
  useFocusBack();
  const box = useFocusTrap();
  const input = useRef<HTMLInputElement>(null);
  const id = useId();
  const { project } = usePageLocation();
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
    input.current?.focus();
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
  // The entries of a group are put together, so that the arrow keys go through them in the order on
  // the page
  const groups = [...new Set(found.map(({ group }) => group))].map((title) => ({
    title,
    items: found.filter(({ group }) => group === title),
  }));
  const idOf = (at: number) => `${id}-${at}`;
  const close = () => search(null);
  const run = (item: Found | undefined) => {
    if (!item) return;
    if (!item.stays) close();
    item.run();
  };
  const step = (by: number) => setChosen(Math.max(0, Math.min(found.length - 1, chosen + by)));
  const placeholder =
    tag === 'all'
      ? 'Go to anything'
      : tag === 'projects'
        ? 'Find a project'
        : `Find in ${inSentence(titleOfTag(tag))}`;
  return (
    <div role="presentation" className={styles.scrim} onMouseDown={close}>
      {/* oxlint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- a press keeps the focus of its field */}
      <div
        ref={box}
        className={styles.box}
        role="dialog"
        aria-modal="true"
        aria-label="Go to"
        onKeyDown={(event) => {
          if (event.key !== 'Escape') return;
          event.preventDefault();
          close();
        }}
        onMouseDown={(event) => {
          event.stopPropagation();
          // The input keeps the focus
          if (!(event.target instanceof HTMLInputElement)) event.preventDefault();
        }}
      >
        <div className={styles.field}>
          {tag !== 'all' && (
            <span className={styles.tag}>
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
            ref={input}
            autoFocus
            data-autofocus
            className={styles.input}
            role="combobox"
            aria-expanded={found.length > 0}
            aria-controls={id}
            aria-activedescendant={found[chosen] && idOf(chosen)}
            aria-autocomplete="list"
            value={text}
            placeholder={placeholder}
            aria-label="Go to"
            onChange={(event) => {
              setText(event.target.value);
              setChosen(0);
            }}
            onKeyDown={(event) => {
              if (event.key === 'Backspace' && text === '' && tagged) widen();
              if (event.key === 'Enter') run(found[chosen]);
              const by = { ArrowDown: 1, ArrowUp: -1 }[event.key];
              if (by === undefined) return;
              event.preventDefault();
              step(by);
            }}
          />
        </div>
        <div className={styles.list}>
          {matches.length === 0 && (
            <p className={styles.none}>
              {query
                ? 'Nothing by that name'
                : tag === 'projects'
                  ? 'No projects yet'
                  : 'Nothing yet'}
            </p>
          )}
          <div id={id} role="listbox" aria-label="Found">
            {groups.map(({ title, items }) => (
              <div key={title ?? ''} role={title ? 'group' : 'presentation'} aria-label={title}>
                {title && (
                  <div className={styles.group} aria-hidden="true">
                    {title}
                  </div>
                )}
                {items.map((item) => {
                  const at = found.indexOf(item);
                  return (
                    <button
                      key={item.key}
                      id={idOf(at)}
                      type="button"
                      role="option"
                      tabIndex={-1}
                      aria-selected={at === chosen}
                      ref={
                        at === chosen
                          ? (element) => element?.scrollIntoView({ block: 'nearest' })
                          : undefined
                      }
                      className={styles.item}
                      onMouseMove={() => setChosen(at)}
                      onClick={() => run(item)}
                    >
                      {item.icon}
                      <b>{item.title}</b>
                      {item.note && <span>{item.note}</span>}
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

// Everything that Go to can find under a tag, in the order on the page
function useFound(tag: Searched, onSettings: () => void): Found[] {
  const { project } = usePageLocation();
  const memory = useMemory();
  const start = useStart();
  const info = useProject(project).data;
  const projects = useProjects().data;
  const defs = useDefs();
  const families = useLibrary().data?.piece_folders;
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
    const opened = project === null ? [] : (memory.pieces[project] ?? []);
    const lately = opened.flatMap(({ screen, at }) =>
      screen.kind === 'piece' && (tag === 'recent' || tag === 'all' || sectionOf(screen) === tag)
        ? {
            key: `recent/${screen.folder}/${screen.name}`,
            group: tag === 'recent' ? undefined : 'Recent',
            icon: PIECE_ICONS[screen.folder],
            title: screen.name,
            note: when(at),
            run: () => go(screen),
          }
        : [],
    );
    if (tag === 'recent') return lately;
    const pieces = SCREEN_FOLDERS.flatMap((folder) => {
      const { many } = PIECE_KINDS[folder];
      const section = SECTION_OF[folder];
      const family = families?.find((each) => each.folder === folder)?.family;
      return (info?.names[folder] ?? []).map((name) => {
        const type = info?.pieceOf(folder, name)?.type ?? undefined;
        return {
          key: `${folder}/${name}`,
          group: many,
          icon: PIECE_ICONS[folder],
          title: name,
          note: type && family ? titleOf(defs, family, type) : undefined,
          also: type,
          section,
          run: () => go({ kind: 'piece', folder, name }),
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
    const makes = SCREEN_FOLDERS.map((folder) => ({
      key: `new/${folder}`,
      group: 'Make',
      icon: PIECE_ICONS[folder],
      title: `New ${inSentence(PIECE_KINDS[folder].one)}`,
      section: SECTION_OF[folder],
      run: () => start(folder),
    }));
    const found: Found[] = [...pieces, ...screens, ...makes];
    return [...lately, ...(tag === 'all' ? found : found.filter((item) => item.section === tag))];
  }, [tag, info, projects, defs, families, project, memory, start, onSettings]);
}
