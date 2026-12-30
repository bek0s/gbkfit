// The problems of a screen: those the library finds in what the user gave,
// and what the screen still needs. A screen puts them in a
// ProblemsProvider; each field that can fix some registers its path (see
// ProblemField), and each problem has one home: the deepest field whose
// path starts its path, or that catches a prefix of it (e.g. the files of
// a dataset catch an unreadable file). A home is marked by a rule at its
// side in the colour of its worst problem, and says its problems in a
// tooltip: fields keep their height, so nothing moves as problems come
// and go. The counter in the head of the screen (see ProblemCounter) lists
// them, each with the name of its field, and leading to it: the field is
// shown (the tab and the folds around it opened, brought into view,
// marked, its tooltip open, focused) until the next click or key. A fold
// (see fold) can say the worst of the problems inside it, e.g. on the head
// of a folded section.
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
import { startsWith, type Path } from '@/shared/lib/options';
import {
  homeOf,
  placeText,
  type ProblemPlace,
  type Problem,
  type Severity,
} from '@/shared/lib/problems';
import { isWithin, openFolds, useFold, type Fold } from '../sheet/fold';

// A field that fixes problems: its place, its element (to bring into view)
// and the innermost fold around it
interface Home extends ProblemPlace {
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
  // Shows the field of a problem, once what holds it is opened (see
  // useProblemReveal)
  lead: (problem: Problem) => void;
  // What opens the holder of a field (see useProblemReveal; null: nothing)
  setReveal: (open: ((path: Path) => void) | null) => void;
  // The home shown (its key; null: none)
  shown: string | null;
}

const Context = createContext<Registry | null>(null);

const keyOf = (path: Path) => JSON.stringify(path);

const NO_PLACES: ProblemPlace[] = [];

// Errors first, then warnings, each in the order given
function bySeverity(problems: readonly Problem[]): Problem[] {
  return [...problems].sort(
    (a, b) => Number(a.severity === 'warning') - Number(b.severity === 'warning'),
  );
}

// places: the names of parts of what the screen is of, by their paths, for
// the problems whose fields have not been shown yet, e.g. of another tab
export function ProblemsProvider({
  problems,
  places = NO_PLACES,
  children,
}: {
  problems: readonly Problem[];
  places?: readonly ProblemPlace[];
  children: ReactNode;
}) {
  // The fields registered, by the key of their path; as they mount and go,
  // the problems find their homes again
  const fields = useRef(new Map<string, Home>());
  // And those that were, e.g. of another tab, for their names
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
  // A home is shown at once, its folds opened and it marked, so that it can
  // be brought into view and focused; until the next click or key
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
      const named: ProblemPlace[] = [...known.current.values(), ...places];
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

export function useRegistry(): Registry {
  const registry = useContext(Context);
  if (registry === null) throw new Error('problems are shown out of a ProblemsProvider');
  return registry;
}

// Opens what holds the field of a problem, e.g. the tab of the parameters,
// by its path, before it is shown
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
export function useProblemHome(path: Path, label: string, catches?: Path) {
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
export const FieldProblems = createContext<readonly Problem[]>([]);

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
