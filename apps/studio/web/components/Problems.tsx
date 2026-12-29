// The display of the problems of a screen (those the library finds in what
// the user gave, and what the screen still needs). A screen puts them in a
// ProblemsProvider; each field that can fix some registers its path
// (useProblemHome), and each problem has one home: the deepest field whose
// path starts its path, or that catches a prefix of it (e.g. the files of
// a dataset catch an unreadable file). A home is marked by a rule at its
// side in the colour of its worst problem, and says its problems in a
// tooltip: fields keep their height, so nothing moves as problems come
// and go. The counter in the head of the screen counts them
// and lists them, each with the name of its field, and leading to it: the
// field is shown (the tab and the folds around it opened, brought into
// view, marked, its tooltip open, focused) until the next click or key. A
// fold (see ui/fold) can say the worst of
// the problems inside it, e.g. on the head of a folded section.
import { Tooltip } from '@mantine/core';
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { flushSync } from 'react-dom';
import { isWithin, openFolds, useFold, type Fold } from './ui/fold';
import { DropPanel } from './ui/overlays';
import { useRefused } from './ui/refused';

export type Severity = 'error' | 'warning';

// A problem of the options of a piece, as the server reports it (see
// its Problem): an error or a warning, the path of the option that fixes
// it ([] if none), and its message
export interface Problem {
  severity: Severity;
  path: (string | number)[];
  message: string;
}

type Path = Problem['path'];

// Whether problems have an error: of warnings alone, the piece is made
export function hasError(problems: readonly Pick<Problem, 'severity'>[]): boolean {
  return problems.some((problem) => problem.severity === 'error');
}

// A problem as people read it: without the place the library prefixes
// (e.g. '[pieces.0] ', or 'params.properties.' of a parameter) nor the
// names of the errors of Python (e.g. 'ValueError: ')
export function problemText(message: string): string {
  return message
    .replace(/^\[[^\]]*\] |^params\.properties\./, '')
    .replace(/\b[A-Za-z]+Error: /g, '');
}

// A field that fixes problems: its path, its name in the list of the
// counter, the prefix whose otherwise homeless problems it takes (if any),
// its element (to bring into view) and the innermost fold around it
interface Home {
  path: Path;
  label: string;
  catches?: Path;
  element: HTMLElement | null;
  fold: Fold | null;
}

interface Registry {
  problems: readonly Problem[];
  // The home of each problem (the key of its path; null: no field)
  homes: Map<Problem, string | null>;
  register: (key: string, home: Home) => () => void;
  lookup: (key: string) => Home | undefined;
  // Where a problem is, as people read it (see placeText)
  placeOf: (problem: Problem) => string;
  // Shows the field of a problem, once what holds it is opened
  // (see useProblemReveal)
  lead: (problem: Problem) => void;
  // What opens the holder of a field (see useProblemReveal; null: nothing)
  setReveal: (open: ((path: Path) => void) | null) => void;
  // The home shown (its key; null: none)
  shown: string | null;
}

const Context = createContext<Registry | null>(null);

const keyOf = (path: Path) => JSON.stringify(path);

const startsWith = (path: Path, prefix: Path) =>
  prefix.length <= path.length && prefix.every((part, i) => part === path[i]);

// The home of a problem among the fields: that whose path, or the prefix
// it catches, starts the most of its path (the path, of the same length;
// null: none)
function homeOf(path: Path, homes: readonly Pick<Home, 'path' | 'catches'>[]): Path | null {
  let best: Path | null = null;
  let length = -1;
  for (const home of homes)
    if (startsWith(path, home.path) && home.path.length > length)
      [best, length] = [home.path, home.path.length];
  for (const home of homes)
    if (home.catches && startsWith(path, home.catches) && home.catches.length > length)
      [best, length] = [home.path, home.catches.length];
  return best;
}

// A part of what a screen is of: its path, and its name
export type Place = Pick<Home, 'path' | 'label' | 'catches'>;

const NO_PLACES: Place[] = [];

// Where a problem is, in the names of a screen: that of its field, and
// what it is in that field, if the field holds more (e.g. "The parameters
// › disk_incl", "The galaxy ngc › components #2 › rnodes")
export function placeText(path: Path, home: { path: Path; label: string } | null): string {
  const inside =
    home === null ? path : startsWith(path, home.path) ? path.slice(home.path.length) : [];
  const parts: string[] = home === null ? [] : [home.label];
  inside.forEach((part, i) => {
    // (a place in a list goes with the name of the list)
    if (typeof part === 'number') parts.push(`${i > 0 ? `${parts.pop()} ` : ''}#${part + 1}`);
    else if (part !== 'properties') parts.push(part);
  });
  return parts.join(' › ');
}

// Errors first, then warnings, each in the order given
function bySeverity(problems: readonly Problem[]): Problem[] {
  return [...problems].sort(
    (a, b) => Number(a.severity === 'warning') - Number(b.severity === 'warning'),
  );
}

// (places: the names of parts of what the screen is of, by their paths, for
// the problems whose fields have not been shown yet, e.g. of another tab)
export function ProblemsProvider({
  problems,
  places = NO_PLACES,
  children,
}: {
  problems: readonly Problem[];
  places?: readonly Place[];
  children: ReactNode;
}) {
  // (the fields registered, by the key of their path; as they mount and
  // go, the problems find their homes again)
  const fields = useRef(new Map<string, Home>());
  // (and those that were, e.g. of another tab, for their names)
  const known = useRef(new Map<string, Home>());
  const [version, setVersion] = useState(0);
  const register = useCallback((key: string, home: Home) => {
    fields.current.set(key, home);
    known.current.set(key, home);
    setVersion((v) => v + 1);
    return () => {
      if (fields.current.get(key) === home) fields.current.delete(key);
      setVersion((v) => v + 1);
    };
  }, []);
  const lookup = useCallback((key: string) => fields.current.get(key), []);
  // (a home is shown at once, its folds opened and it marked, so that it
  // can be brought into view and focused; until the next click or key)
  const [shown, setShown] = useState<string | null>(null);
  const show = useCallback((key: string) => {
    const home = fields.current.get(key);
    if (!home) return;
    flushSync(() => {
      openFolds(home.fold);
      setShown(key);
    });
    home.element?.scrollIntoView({ block: 'center', behavior: 'smooth' });
    if (home.element) firstControl(home.element)?.focus({ preventScroll: true });
  }, []);
  const reveal = useRef<((path: Path) => void) | null>(null);
  const setReveal = useCallback((open: ((path: Path) => void) | null) => {
    reveal.current = open;
  }, []);
  const lead = useCallback(
    (problem: Problem) => {
      flushSync(() => reveal.current?.(problem.path));
      const home = homeOf(problem.path, [...fields.current.values()]);
      if (home) show(keyOf(home));
    },
    [show],
  );
  const placeOf = useCallback(
    (problem: Problem) => {
      const named: Place[] = [...known.current.values(), ...places];
      const path = homeOf(problem.path, named);
      return placeText(problem.path, named.find((place) => place.path === path) ?? null);
    },
    [places],
  );
  useEffect(() => {
    if (shown === null) return;
    const hide = () => setShown(null);
    document.addEventListener('pointerdown', hide, true);
    document.addEventListener('keydown', hide, true);
    return () => {
      document.removeEventListener('pointerdown', hide, true);
      document.removeEventListener('keydown', hide, true);
    };
  }, [shown]);
  const homes = useMemo(() => {
    const listed = [...fields.current.values()];
    return new Map(
      problems.map((problem) => {
        const home = homeOf(problem.path, listed);
        return [problem, home && keyOf(home)] as const;
      }),
    );
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- the version is that of the fields
  }, [problems, version]);
  const value = useMemo(
    () => ({ problems, homes, register, lookup, placeOf, lead, setReveal, shown }),
    [problems, homes, register, lookup, placeOf, lead, setReveal, shown],
  );
  return <Context.Provider value={value}>{children}</Context.Provider>;
}

function useRegistry(): Registry {
  const registry = useContext(Context);
  if (registry === null) throw new Error('problems are shown out of a ProblemsProvider');
  return registry;
}

// Opens what holds the field of a problem, by its path, before it is shown
// (e.g. the tab of the parameters)
export function useProblemReveal(open: (path: Path) => void) {
  const { setReveal } = useRegistry();
  useLayoutEffect(() => {
    setReveal(open);
    return () => setReveal(null);
  }, [setReveal, open]);
}

// The first control of an element that can take the focus, if any
function firstControl(element: HTMLElement): HTMLElement | null {
  const controls = element.querySelectorAll<HTMLElement>(
    'input:not([type="hidden"]), button, select, textarea, [tabindex]:not([tabindex="-1"])',
  );
  return [...controls].find((control) => !control.matches(':disabled')) ?? null;
}

// Registers a field as the home of the problems of its path (see homeOf);
// gives the ref of its element, its problems, worst first, the worst
// severity of them (null: none), their messages, and whether it is shown
// (see ProblemCounter)
function useProblemHome(path: Path, label: string, catches?: Path) {
  const { problems, homes, register, shown } = useRegistry();
  const fold = useFold();
  const key = keyOf(path);
  const catchKey = catches && keyOf(catches);
  const [element, setElement] = useState<HTMLElement | null>(null);
  useLayoutEffect(
    () =>
      register(key, {
        path: JSON.parse(key) as Path,
        label,
        catches: catchKey ? (JSON.parse(catchKey) as Path) : undefined,
        element,
        fold,
      }),
    [register, key, label, catchKey, element, fold],
  );
  const own = bySeverity(problems.filter((problem) => homes.get(problem) === key));
  return {
    ref: setElement,
    problems: own,
    severity: own[0]?.severity ?? null,
    messages: own.map((problem) => problem.message),
    shown: shown === key && own.length > 0,
  };
}

// The worst severity of the problems whose homes are in a fold (null:
// none, or no problems around), e.g. for the head of a folded section
export function useSeverityWithin(foldId: string): Severity | null {
  const registry = useContext(Context);
  if (registry === null) return null;
  const { problems, homes, lookup } = registry;
  const within = problems.filter((problem) => {
    const key = homes.get(problem);
    return key != null && isWithin(lookup(key)?.fold ?? null, foldId);
  });
  return bySeverity(within)[0]?.severity ?? null;
}

// The problems of the field around (see ProblemField), for what it holds
// to mark its parts (see useProblemsAt): e.g. those of a row, in the
// lines of what it reads
const FieldProblems = createContext<readonly Problem[]>([]);

// The problems of the field around at a path, worst first: those of the
// path itself (exact), or of it and under it (none: no path)
function useFieldProblemsAt(path: Path | null, exact: boolean): Problem[] {
  const problems = useContext(FieldProblems);
  if (path === null) return [];
  return bySeverity(
    problems.filter((problem) =>
      exact ? keyOf(problem.path) === keyOf(path) : startsWith(problem.path, path),
    ),
  );
}

// The worst severity of the problems of the field around at a path (null:
// none, or no path; see useFieldProblemsAt); e.g. of one part of what the
// field shows
export function useProblemsAt(path: Path | null, exact = false): Severity | null {
  return useFieldProblemsAt(path, exact)[0]?.severity ?? null;
}

// A field (or a group of them) that fixes the problems of a path: marked
// by a rule at its side while it has any, which it says on hover, or
// while it is shown; what it holds can mark the parts they are of (see
// useProblemsAt)
export function ProblemField({
  path,
  label,
  catches,
  className,
  children,
}: {
  path: Path;
  label: string;
  catches?: Path;
  className?: string;
  children: ReactNode;
}) {
  const home = useProblemHome(path, label, catches);
  return (
    <Tooltip
      label={home.messages.join('\n')}
      disabled={home.messages.length === 0}
      opened={home.shown || undefined}
      multiline
      maw={360}
      position="top-start"
      openDelay={120}
      classNames={{ tooltip: 'problem-tip' }}
      events={{ hover: true, focus: true, touch: true }}
    >
      <div
        ref={home.ref}
        className={['problem-field', className].filter(Boolean).join(' ')}
        data-severity={home.severity ?? undefined}
        data-shown={home.shown || undefined}
      >
        <FieldProblems.Provider value={home.problems}>{children}</FieldProblems.Provider>
      </div>
    </Tooltip>
  );
}

export function ProblemSign({ severity }: { severity: Severity }) {
  return (
    <svg
      className="problem-sign"
      data-severity={severity}
      viewBox="0 0 16 16"
      aria-label={severity}
    >
      {severity === 'error' ? (
        <>
          <circle cx="8" cy="8" r="6.5" />
          <path d="M8 4.6v4.2M8 11.1v.3" />
        </>
      ) : (
        <>
          <path d="M8 1.9 14.6 13.6H1.4Z" />
          <path d="M8 6.2v3.6M8 11.6v.3" />
        </>
      )}
    </svg>
  );
}

// The problems, worst first, each with the label of its field (empty if
// none is shown), where it is (see placeText) and what leads to it (as the
// list of ProblemCounter): e.g. what a picture that cannot be drawn names
export function useProblemList(): {
  problem: Problem;
  label: string;
  place: string;
  lead: () => void;
}[] {
  const { problems, homes, lookup, placeOf, lead } = useRegistry();
  return bySeverity(problems).map((problem) => {
    const key = homes.get(problem);
    return {
      problem,
      label: (key && lookup(key)?.label) ?? '',
      place: placeOf(problem),
      lead: () => lead(problem),
    };
  });
}

// The count of the errors (the numbers typed that no field can take among
// them, see refused) and of the warnings, of a fixed width; a click lists
// them all, each leading to its field; warnings: those of the screen that
// are of no field (e.g. of its file)
export function ProblemCounter({ warnings: ofScreen = [] }: { warnings?: string[] }) {
  const { problems } = useRegistry();
  const others = ofScreen.map((message) => ({
    problem: { severity: 'warning' as const, message },
    place: '',
    lead: null,
  }));
  const refused = useRefused().map(({ label, message, element }) => ({
    problem: { severity: 'error' as const, message },
    place: label,
    lead: () => {
      element.current?.scrollIntoView({ block: 'center', behavior: 'smooth' });
      element.current?.focus({ preventScroll: true });
    },
  }));
  const list = [...refused, ...useProblemList(), ...others];
  const errors = refused.length + problems.filter((problem) => problem.severity === 'error').length;
  const warnings = list.length - errors;
  return (
    <DropPanel
      title="Errors and warnings"
      position="bottom-end"
      width={420}
      buttonClass="bar-button problem-counter"
      className="problem-list"
      target={
        <>
          <span
            data-severity="error"
            data-none={errors === 0 || undefined}
            aria-label={`${errors} ${errors === 1 ? 'error' : 'errors'}`}
          >
            <ProblemSign severity="error" />
            {errors}
          </span>
          <span
            data-severity="warning"
            data-none={warnings === 0 || undefined}
            aria-label={`${warnings} ${warnings === 1 ? 'warning' : 'warnings'}`}
          >
            <ProblemSign severity="warning" />
            {warnings}
          </span>
        </>
      }
    >
      {(close) =>
        list.length === 0 ? (
          <p>No errors, no warnings</p>
        ) : (
          list.map(({ problem, place, lead }, i) => (
            <button
              key={i}
              type="button"
              className="problem-list-item"
              data-severity={problem.severity}
              disabled={lead === null}
              onClick={() => {
                close();
                lead?.();
              }}
            >
              <ProblemSign severity={problem.severity} />
              <span className="problem-list-text">
                {place && <span className="problem-list-place">{place}</span>}
                {problem.message}
              </span>
            </button>
          ))
        )
      }
    </DropPanel>
  );
}
