// The screens of the stage, and their addresses, of the project they are
// of and of the screen (#project/<project>/ and then home,
// block/<folder>/<name>, new-dataset or section/<key>; of a fit
// that shows a run, .../run/<number>), so that the browser's back,
// forward, reload and bookmarks keep both.
import { BLOCK_KINDS, foldersOf, isBlockFolder, type BlockFolder } from './blockKinds';
import { isSection, type SectionKey } from './sections';

export type Screen =
  | { kind: 'home' }
  // The overview of a section: of all the blocks of a folder of it (none:
  // of its first)
  | { kind: 'section'; key: SectionKey; folder?: BlockFolder }
  // A block; of a fit, with the run it shows, by its number (none: the
  // next one)
  | { kind: 'block'; folder: BlockFolder; name: string; run?: number }
  // A dataset being added
  | { kind: 'new-dataset' };

// The overview that lists the blocks of a folder
export function overviewOf(folder: BlockFolder): Screen {
  const key = BLOCK_KINDS[folder].section;
  return foldersOf(key)[0] === folder ? { kind: 'section', key } : { kind: 'section', key, folder };
}

// The section of a screen
export function sectionOf(screen: Screen): SectionKey {
  switch (screen.kind) {
    case 'home':
      return 'home';
    case 'section':
      return screen.key;
    case 'block':
      return BLOCK_KINDS[screen.folder].section;
    case 'new-dataset':
      return 'data';
  }
}

// The address of a screen of a project (null: with none open)
export function address(project: string | null, screen: Screen): string {
  return `#${project === null ? '' : `project/${encodeURIComponent(project)}/`}${screenAddress(screen)}`;
}

function screenAddress(screen: Screen): string {
  if (screen.kind === 'block')
    return `block/${screen.folder}/${encodeURIComponent(screen.name)}${screen.run === undefined ? '' : `/run/${screen.run}`}`;
  if (screen.kind === 'section')
    return `section/${screen.key}${screen.folder === undefined ? '' : `/${screen.folder}`}`;
  return screen.kind;
}

// The project and the screen of an address; no project (null) of one that
// does not say it, and the home of one that is not of a screen
export function parseAddress(hash: string): { project: string | null; screen: Screen } {
  const parts = hash.replace(/^#/, '').split('/');
  if (parts[0] === 'project' && parts.length > 1)
    return { project: decodeURIComponent(parts[1]), screen: parseScreen(parts.slice(2)) };
  return { project: null, screen: parseScreen(parts) };
}

function parseScreen([kind, ...rest]: string[]): Screen {
  const [key, name, , run] = rest;
  if (kind === 'new-dataset') return { kind };
  if (kind === 'block' && isBlockFolder(key)) {
    if (rest.length === 2) return { kind, folder: key, name: decodeURIComponent(name) };
    if (rest.length === 4 && rest[2] === 'run' && /^\d+$/.test(run))
      return { kind, folder: key, name: decodeURIComponent(name), run: Number(run) };
  }
  if (kind === 'section' && isSection(key)) {
    if (rest.length === 1) return { kind, key };
    if (rest.length === 2 && isBlockFolder(name) && BLOCK_KINDS[name].section === key)
      return { kind, key, folder: name };
  }
  return { kind: 'home' };
}

// Whether two screens are one, whatever the run they show
export function sameScreen(a: Screen, b: Screen): boolean {
  const whole = (screen: Screen) =>
    screenAddress(screen.kind === 'block' ? { ...screen, run: undefined } : screen);
  return whole(a) === whole(b);
}
