// What the page remembers about the projects: the open project, the recent projects and pieces, the
// last screen of each section, and what was renamed, so that an address with an old name still
// works. The browser stores it (see memoryStore.ts). The functions here take a memory and return
// the changed one.
import type { PieceId } from '@/entities/project/pieceKinds';
import { sameScreen, sectionOf, type Screen } from './navigation';
import type { SectionKey } from './sections';

// Something that was opened, and the time (ISO 8601)
type Opened<T> = T & { at: string };

// Old names, each with the name that came next
type Names = Record<string, string>;

export interface Memory {
  // The path of the project that was open last; null if the user closed it
  project: string | null;
  // The projects, and the pieces of each project, that were opened, the latest first
  projects: Opened<{ path: string }>[];
  pieces: Record<string, Opened<{ screen: Screen }>[]>;
  // The last screen of each section of a project. It is a piece or the overview.
  places: Record<string, Partial<Record<SectionKey, Screen>>>;
  // The renamed projects, and for each project its renamed pieces by their folder
  renames: { projects: Names; pieces: Record<string, Record<string, Names>> };
}

export const NOTHING: Memory = {
  project: null,
  projects: [],
  pieces: {},
  places: {},
  renames: { projects: {}, pieces: {} },
};

// How many recent projects or pieces a list shows. The search shows all of them.
export const RECENT = 5;

// How many projects, and how many pieces of each, are remembered. This is more than a list shows,
// so that a list stays full when the user removes entries.
const REMEMBERED = 40;

// The memory after a screen is shown. The project and the piece move to the front of the recent
// ones, and the section will open at this screen again. `at` is the time.
export function withShown(
  memory: Memory,
  { project, screen }: { project: string | null; screen: Screen },
  at: string,
): Memory {
  if (project === null) return { ...memory, project };
  const next = { ...memory, project };
  if (project !== memory.project)
    next.projects = latestFirst(
      memory.projects,
      { path: project, at },
      (each) => each.path === project,
    );
  if (screen.kind === 'piece')
    next.pieces = {
      ...memory.pieces,
      [project]: latestFirst(memory.pieces[project] ?? [], { screen, at }, (each) =>
        sameScreen(each.screen, screen),
      ),
    };
  if (screen.kind === 'piece' || screen.kind === 'section')
    next.places = {
      ...memory.places,
      [project]: { ...memory.places[project], [sectionOf(screen)]: screen },
    };
  return next;
}

// Remove a project from the recent ones
export function withoutProject(memory: Memory, path: string): Memory {
  return { ...memory, projects: memory.projects.filter((each) => each.path !== path) };
}

// Remove the recent projects that the workspace does not have any more
export function withProjectsOf(memory: Memory, paths: string[]): Memory {
  if (memory.projects.every(({ path }) => paths.includes(path))) return memory;
  return { ...memory, projects: memory.projects.filter(({ path }) => paths.includes(path)) };
}

// Remove a piece from the recent ones
export function withPieceForgotten(memory: Memory, project: string, screen: Screen): Memory {
  const others = (memory.pieces[project] ?? []).filter((each) => !sameScreen(each.screen, screen));
  return { ...memory, pieces: { ...memory.pieces, [project]: others } };
}

// The memory after a project was renamed or deleted. `to` is the new path, or null if it was
// deleted.
export function withProjectMoved(memory: Memory, path: string, to: string | null): Memory {
  const moved = <T>({ [path]: own, ...others }: Record<string, T>): Record<string, T> =>
    to === null || own === undefined ? others : { ...others, [to]: own };
  return {
    ...memory,
    projects:
      to === null
        ? withoutProject(memory, path).projects
        : memory.projects.map((each) => (each.path === path ? { ...each, path: to } : each)),
    pieces: moved(memory.pieces),
    places: moved(memory.places),
    renames: {
      projects: to === null ? memory.renames.projects : { ...memory.renames.projects, [path]: to },
      pieces: moved(memory.renames.pieces),
    },
  };
}

// The memory after a piece was renamed or deleted. `to` is the new name, or null if it was deleted.
export function withPieceMoved(
  memory: Memory,
  project: string,
  { folder, name }: PieceId,
  to: string | null,
): Memory {
  const now = (screen: Screen) => screenMoved(screen, { folder, name }, to);
  const places = Object.entries(memory.places[project] ?? {}).flatMap(([key, screen]) => {
    const next = now(screen);
    return next === null ? [] : [[key, next]];
  });
  const renames = memory.renames.pieces[project];
  return {
    ...memory,
    pieces: {
      ...memory.pieces,
      [project]: (memory.pieces[project] ?? []).flatMap((each) => {
        const screen = now(each.screen);
        return screen === null ? [] : [{ ...each, screen }];
      }),
    },
    places: { ...memory.places, [project]: Object.fromEntries(places) },
    renames:
      to === null
        ? memory.renames
        : {
            ...memory.renames,
            pieces: {
              ...memory.renames.pieces,
              [project]: { ...renames, [folder]: { ...renames?.[folder], [name]: to } },
            },
          },
  };
}

// The screen after a piece was renamed or deleted. A renamed piece keeps its screen, with the shown
// run. The result is null if the screen showed the deleted piece.
export function screenMoved(
  screen: Screen,
  { folder, name }: PieceId,
  to: string | null,
): Screen | null {
  if (screen.kind !== 'piece' || screen.folder !== folder || screen.name !== name) return screen;
  return to === null ? null : { ...screen, name: to };
}

// The present path of a project that the workspace does not have under its old path. null if it was
// not renamed, or if it is gone.
export function projectNow(memory: Memory, path: string, paths: string[]): string | null {
  return nameNow(path, memory.renames.projects, paths);
}

// The present name of a piece, in the same way
export function pieceNow(
  memory: Memory,
  project: string,
  { folder, name }: PieceId,
  names: string[],
): string | null {
  return nameNow(name, memory.renames.pieces[project]?.[folder] ?? {}, names);
}

// A name can be changed and changed back, so the chain of names can be a loop
function nameNow(name: string, renames: Names, names: string[]): string | null {
  const seen = new Set<string>();
  let now: string | undefined = name;
  while (now !== undefined && !names.includes(now)) {
    if (seen.has(now)) return null;
    seen.add(now);
    now = renames[now];
  }
  return now ?? null;
}

function latestFirst<T>(list: T[], item: T, isSame: (other: T) => boolean): T[] {
  return [item, ...list.filter((other) => !isSame(other))].slice(0, REMEMBERED);
}
