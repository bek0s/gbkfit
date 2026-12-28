// The screens of the stage, and their addresses, of the project they are
// of and of the screen (#project/<project>/ and then home,
// block/<folder>/<name>, new-dataset/<kind> or section/<key>; of a fit
// that shows a run, .../run/<number>), so that the browser's back,
// forward, reload and bookmarks keep both.
import { sectionNamed, sectionOfFolder, type SectionKey } from './sections';

export type Screen =
  | { kind: 'home' }
  // The overview of a section: of all the blocks of a folder of it (none:
  // of its first)
  | { kind: 'section'; key: SectionKey; folder?: string }
  // A block; of a fit, with the run it shows, by its number (none: the
  // next one)
  | { kind: 'block'; folder: string; name: string; run?: number }
  // A dataset being added: its kind of data (see KINDS, screens/dataset)
  | { kind: 'new-dataset'; data: string };

// The overview that lists the blocks of a folder
export function overviewOf(folder: string): Screen {
  const key = sectionOfFolder(folder);
  return sectionNamed(key).groups[0]?.folder === folder ? { kind: 'section', key } : { kind: 'section', key, folder };
}

// The address of a screen of a project (null: with none open)
export function address(project: string | null, screen: Screen): string {
  return `#${project === null ? '' : `project/${encodeURIComponent(project)}/`}${screenAddress(screen)}`;
}

function screenAddress(screen: Screen): string {
  if (screen.kind === 'block') return `block/${screen.folder}/${encodeURIComponent(screen.name)}${screen.run === undefined ? '' : `/run/${screen.run}`}`;
  if (screen.kind === 'new-dataset') return `new-dataset/${screen.data}`;
  if (screen.kind === 'section') return `section/${screen.key}${screen.folder === undefined ? '' : `/${screen.folder}`}`;
  return screen.kind;
}

// The project and the screen of an address; no project (null) of one that
// does not say it, and the home of one that is not of a screen
export function parseAddress(hash: string): { project: string | null; screen: Screen } {
  const parts = hash.replace(/^#/, '').split('/');
  if (parts[0] === 'project' && parts.length > 1) return { project: decodeURIComponent(parts[1]), screen: parseScreen(parts.slice(2)) };
  return { project: null, screen: parseScreen(parts) };
}

function parseScreen([kind, ...rest]: string[]): Screen {
  if (kind === 'block' && rest.length === 2) return { kind, folder: rest[0], name: decodeURIComponent(rest[1]) };
  if (kind === 'block' && rest.length === 4 && rest[2] === 'run' && /^\d+$/.test(rest[3])) return { kind, folder: rest[0], name: decodeURIComponent(rest[1]), run: Number(rest[3]) };
  if (kind === 'new-dataset' && rest.length === 1) return { kind, data: rest[0] };
  if (kind === 'section' && isSection(rest[0])) {
    if (rest.length === 1) return { kind, key: rest[0] };
    if (rest.length === 2 && sectionOfFolder(rest[1]) === rest[0]) return { kind, key: rest[0], folder: rest[1] };
  }
  return { kind: 'home' };
}

function isSection(key: string): key is SectionKey {
  return ['home', 'data', 'galaxies', 'lenses', 'observations', 'compare', 'fit'].includes(key);
}

// Whether two screens are one, whatever the run they show
export function sameScreen(a: Screen, b: Screen): boolean {
  const whole = (screen: Screen) => screenAddress(screen.kind === 'block' ? { ...screen, run: undefined } : screen);
  return whole(a) === whole(b);
}

// The name that something has now, of one it had: of what it was renamed
// to since (renames: each old name with the next); null if none exists
export function nameNow(name: string, renames: Record<string, string>, exists: (name: string) => boolean): string | null {
  const seen = new Set<string>();
  let now: string | undefined = name;
  while (now !== undefined && !exists(now)) {
    if (seen.has(now)) return null;
    seen.add(now);
    now = renames[now];
  }
  return now ?? null;
}
