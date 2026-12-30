// What the page remembers of the projects of the workspace: the one open,
// the projects and the pieces of each opened last, where each section was
// left, and what was renamed since, so that an address of an old name still
// leads to it. Kept in the browser (see memoryStore.ts); each change here
// gives the memory that follows from it.
import type { PieceId } from '@/entities/project/pieceKinds';
import { sameScreen, sectionOf, type Screen } from './navigation';
import type { SectionKey } from './sections';

// Something opened, and when (ISO 8601)
type Opened<T> = T & { at: string };

// Each old name, with the next
type Names = Record<string, string>;

export interface Memory {
  // The path of the project open last (null: it was closed)
  project: string | null;
  // The projects, and the pieces of each, opened last, the latest first
  projects: Opened<{ path: string }>[];
  pieces: Record<string, Opened<{ screen: Screen }>[]>;
  // Where each section of a project was left: its screen shown last (a piece
  // of it, or its overview)
  places: Record<string, Partial<Record<SectionKey, Screen>>>;
  // The projects renamed, and the pieces of each by their folder
  renames: { projects: Names; pieces: Record<string, Record<string, Names>> };
}

export const NOTHING: Memory = {
  project: null,
  projects: [],
  pieces: {},
  places: {},
  renames: { projects: {}, pieces: {} },
};

// How many of what was opened last a list shows (the search has them all)
export const RECENT = 5;

// How many projects, and pieces of each, are remembered as opened: more than
// are shown at first, so that others take the place of those taken off
const REMEMBERED = 40;

// A project shown is the latest of those opened, a piece shown the latest of
// its own, and a piece or an overview shown is where its section is left
// (at: when)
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

// A project taken off those opened last
export function withoutProject(memory: Memory, path: string): Memory {
  return { ...memory, projects: memory.projects.filter((each) => each.path !== path) };
}

// Only the projects that the workspace has are among those opened last
export function withProjectsOf(memory: Memory, paths: string[]): Memory {
  if (memory.projects.every(({ path }) => paths.includes(path))) return memory;
  return { ...memory, projects: memory.projects.filter(({ path }) => paths.includes(path)) };
}

// A piece of a project taken off those opened last
export function withPieceForgotten(memory: Memory, project: string, screen: Screen): Memory {
  const others = (memory.pieces[project] ?? []).filter((each) => !sameScreen(each.screen, screen));
  return { ...memory, pieces: { ...memory.pieces, [project]: others } };
}

// A project renamed (to: its new path) or deleted (null)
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

// A piece of a project renamed (to: its new name) or deleted (null)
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

// A screen once a piece is renamed, with the run it shows (null: it was the
// screen of the piece, which is deleted)
export function screenMoved(
  screen: Screen,
  { folder, name }: PieceId,
  to: string | null,
): Screen | null {
  if (screen.kind !== 'piece' || screen.folder !== folder || screen.name !== name) return screen;
  return to === null ? null : { ...screen, name: to };
}

// The path that a project no longer among those of the workspace has now, if
// it was renamed (null: it was not, or is gone)
export function projectNow(memory: Memory, path: string, paths: string[]): string | null {
  return nameNow(path, memory.renames.projects, paths);
}

// The same of the name of a piece, among those of its folder
export function pieceNow(
  memory: Memory,
  project: string,
  { folder, name }: PieceId,
  names: string[],
): string | null {
  return nameNow(name, memory.renames.pieces[project]?.[folder] ?? {}, names);
}

// (one name can be renamed to another and back)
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
