// The screens and their addresses. An address holds the project and the screen, so that the
// browser's back button, reload and bookmarks work. It starts with #project/<project>/, followed by
// home, new-dataset, section/<key> or block/<folder>/<name>. A fit that shows a run ends with
// /run/<number>.
import { hasScreen, type ScreenFolder } from '@/entities/project/pieceKinds';
import { foldersOf, isSection, SECTION_OF, type SectionKey } from './sections';

export type Screen =
  | { kind: 'home' }
  // The overview of a section, with all pieces of one of its folders. Without a folder it is the
  // first one.
  | { kind: 'section'; key: SectionKey; folder?: ScreenFolder }
  // A piece. A fit can also have the number of the shown run. Without a number the fit shows the
  // next run.
  | { kind: 'piece'; folder: ScreenFolder; name: string; run?: number }
  // A dataset that is being added
  | { kind: 'new-dataset' };

// The overview that lists the pieces of a folder
export function overviewOf(folder: ScreenFolder): Screen {
  const key = SECTION_OF[folder];
  return foldersOf(key)[0] === folder ? { kind: 'section', key } : { kind: 'section', key, folder };
}

// The section that a screen belongs to
export function sectionOf(screen: Screen): SectionKey {
  switch (screen.kind) {
    case 'home':
      return 'home';
    case 'section':
      return screen.key;
    case 'piece':
      return SECTION_OF[screen.folder];
    case 'new-dataset':
      return 'data';
  }
}

// The address of a screen; the project is null if none is open
export function address(project: string | null, screen: Screen): string {
  return `#${project === null ? '' : `project/${encodeURIComponent(project)}/`}${screenAddress(screen)}`;
}

function screenAddress(screen: Screen): string {
  if (screen.kind === 'piece')
    return `piece/${screen.folder}/${encodeURIComponent(screen.name)}${screen.run === undefined ? '' : `/run/${screen.run}`}`;
  if (screen.kind === 'section')
    return `section/${screen.key}${screen.folder === undefined ? '' : `/${screen.folder}`}`;
  return screen.kind;
}

// The project and the screen of an address. The project is null if the address has none. An address
// that is not valid leads to the home screen.
export function parseAddress(hash: string): { project: string | null; screen: Screen } {
  const parts = hash.replace(/^#/, '').split('/');
  if (parts[0] === 'project' && parts.length > 1)
    return { project: decodeURIComponent(parts[1]), screen: parseScreen(parts.slice(2)) };
  return { project: null, screen: parseScreen(parts) };
}

function parseScreen([kind, ...rest]: string[]): Screen {
  const [key, name, , run] = rest;
  if (kind === 'new-dataset') return { kind };
  if (kind === 'piece' && hasScreen(key)) {
    if (rest.length === 2) return { kind, folder: key, name: decodeURIComponent(name) };
    if (rest.length === 4 && rest[2] === 'run' && /^\d+$/.test(run))
      return { kind, folder: key, name: decodeURIComponent(name), run: Number(run) };
  }
  if (kind === 'section' && isSection(key)) {
    if (rest.length === 1) return { kind, key };
    if (rest.length === 2 && hasScreen(name) && SECTION_OF[name] === key)
      return { kind, key, folder: name };
  }
  return { kind: 'home' };
}

// Whether two screens are the same, apart from the shown run
export function sameScreen(a: Screen, b: Screen): boolean {
  const whole = (screen: Screen) =>
    screenAddress(screen.kind === 'piece' ? { ...screen, run: undefined } : screen);
  return whole(a) === whole(b);
}
