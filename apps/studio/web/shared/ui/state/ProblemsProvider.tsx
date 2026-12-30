// The problems of a screen: the ones that the library finds, and what the screen still needs from
// the user.
//
// A screen gives its problems to a ProblemsProvider. Each field registers the path whose problems
// it can fix (see ProblemField). A problem is shown at one field only, which is called its home:
// the field whose path matches the longest beginning of the problem's path. A field can also catch
// the problems of another path. The files of a dataset, for example, catch the problem of an
// unreadable file.
//
// The home shows a line at its side in the colour of the worst problem, and the messages in a
// tooltip. So nothing on the page moves when problems come and go. ProblemCounter, in the head of
// the screen, lists all problems. A click in this list leads to the home of a problem: the tab and
// the folds around the field are opened, and the field is scrolled into view, marked and focused,
// with its tooltip open, until the next click or key.
//
// A fold can show the worst of the problems inside it, e.g. on the head of a folded section (see
// fold).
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

// A field that shows problems: its place, its element and the innermost fold around it
interface Home extends ProblemPlace {
  element: HTMLElement | null;
  fold: Fold | null;
}

interface Registry {
  problems: readonly Problem[];
  // The key of the home of each problem; null if no field is its home
  homes: Map<Problem, string | null>;
  register: (key: string, home: Home) => () => void;
  lookup: (key: string) => Home | undefined;
  // The place of a problem in the words of the screen (see placeText)
  placeOf: (problem: Problem) => string;
  // Lead the user to the field of a problem. First the tab or the fold that holds the field is
  // opened (see useProblemReveal).
  lead: (problem: Problem) => void;
  // Sets the function that opens the tab of a field (see useProblemReveal); null to remove it
  setReveal: (open: ((path: Path) => void) | null) => void;
  // The key of the home that the user was led to; null if there is none
  shown: string | null;
}

const Context = createContext<Registry | null>(null);

const keyOf = (path: Path) => JSON.stringify(path);

const NO_PLACES: ProblemPlace[] = [];

// Errors first, then warnings. The order within each group stays.
function bySeverity(problems: readonly Problem[]): Problem[] {
  return [...problems].sort(
    (a, b) => Number(a.severity === 'warning') - Number(b.severity === 'warning'),
  );
}

// `places` names parts of the screen by their paths. The names are used for problems whose fields
// have not been on the page yet, e.g. in another tab.
export function ProblemsProvider({
  problems,
  places = NO_PLACES,
  children,
}: {
  problems: readonly Problem[];
  places?: readonly ProblemPlace[];
  children: ReactNode;
}) {
  // The registered fields by the key of their path. When a field comes or goes, the homes of the
  // problems are found again.
  const fields = useRef(new Map<string, Home>());
  // The fields that have been on the page before, e.g. in another tab. Only their names are still
  // used.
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
  // Open the folds around a home and mark it. This happens at once, so that the field can then be
  // scrolled into view and focused. The mark stays until the next click or key.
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

// Give the screen's function that opens the tab of a field by the path of a problem. It is called
// before the user is led to the field.
export function useProblemReveal(open: (path: Path) => void) {
  const { setReveal } = useRegistry();
  useLayoutEffect(() => {
    setReveal(open);
    return () => setReveal(null);
  }, [setReveal, open]);
}

// The first control in an element that can take the focus
function firstControl(element: HTMLElement): HTMLElement | null {
  const controls = element.querySelectorAll<HTMLElement>(
    'input:not([type="hidden"]), button, select, textarea, [tabindex]:not([tabindex="-1"])',
  );
  return [...controls].find((control) => !control.matches(':disabled')) ?? null;
}

// Register a field as a home for the problems of its path (see homeOf). The result has the ref for
// the element of the field, the problems with the worst first, the worst severity (null without
// problems), the messages, and whether the user was just led to this field.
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

// The worst severity among the problems inside a fold, e.g. for the head of a folded section; null
// if there are none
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

// The problems of the field around a component. The component uses them to mark its own parts (see
// useProblemsAt), e.g. the lines of a row that shows several values.
export const FieldProblems = createContext<readonly Problem[]>([]);

// The problems of the surrounding field at a path, the worst first. With `exact` only problems of
// the path itself count, otherwise also those under it. Without a path there are none.
function useFieldProblemsAt(path: Path | null, exact: boolean): Problem[] {
  const problems = useContext(FieldProblems);
  if (path === null) return [];
  return bySeverity(
    problems.filter((problem) =>
      exact ? keyOf(problem.path) === keyOf(path) : startsWith(problem.path, path),
    ),
  );
}

// The worst severity among the problems of the surrounding field at a path, e.g. for one part of
// what the field shows; null if there are none (see useFieldProblemsAt)
export function useProblemsAt(path: Path | null, exact = false): Severity | null {
  return useFieldProblemsAt(path, exact)[0]?.severity ?? null;
}

// All problems, the worst first, each with the label of its field, its place in words (see
// placeText) and the function that leads to it. The label is empty if no field is the home.
// ProblemCounter lists them, and a picture that cannot be drawn names them.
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
