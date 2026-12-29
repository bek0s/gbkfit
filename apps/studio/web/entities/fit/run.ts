// A run of a fit as its page shows it: its state, its files, its result
// (see result.ts), the recipe of its best fit and the observations of its
// data.
import { useMemo } from 'react';
import { isObject } from '@/entities/library/schema';
import { stoppedText } from '@/entities/run/progress';
import { useRunProgress } from '@/entities/run/queries';
import { isGoing, signOf, type Signed } from '@/entities/run/states';
import type { AnyRun, ProgressHistory } from '@/shared/api/contract';
import { useFileOptions, useFileText, useManifest } from '@/shared/api/queries';
import { itemsOf, type Options } from './recipe';
import type { FitResult } from './result';

// An observation of a fit: its name (that in the fit, else that of its
// piece; null: neither, as the library labels it), and its type (null: not known yet)
export interface FitObservation {
  name: string | null;
  type: string | null;
}

export interface FitRun {
  // It among the runs of its fit, and its folder
  entry: AnyRun;
  run: string;
  state: Signed;
  isRunning: boolean;
  // (its files on their way, so that what it has is not known yet)
  isReading: boolean;
  // (changes as its files do)
  version: string;
  products: Product[];
  // The path of its product of a kind (null: none)
  pathOf: (kind: string) => string | null;
  // Its result (null: none, or not read), and why it, or the whole run,
  // cannot be read
  result: FitResult | null;
  failed: string | null;
  // Its recipe as it ran; and that which starts at its best fit: its path,
  // and what it says
  config: Options | null;
  bestPath: string | null;
  best: Options | null;
  observations: FitObservation[];
  // Its progress, of one that runs or stopped, and where it stopped
  progress: ProgressHistory;
  stopped: string | null;
}

const NO_PROGRESS: ProgressHistory = { points: [], best: null };

type Product = NonNullable<ReturnType<typeof useManifest>['data']>['products'][number];

// The recipe of a run that starts at its best fit, the solution of its
// result (fit/restart.yaml); of one that is still to write it, at the
// lowest chi-square so far (fit/best.yaml), which can be of a point that
// its fitter only tried
export function fittedConfig<P extends { kind?: unknown }>(products: P[]): P | undefined {
  return (
    products.find((p) => p.kind === 'restart_config') ??
    products.find((p) => p.kind === 'best_config')
  );
}

// The type of the options of an observation (null: not known)
export function observationType(options: Options | null | undefined): string | null {
  return typeof options?.type === 'string' ? options.type : null;
}

export function useFitRun(entry: AnyRun | null): FitRun | null {
  const run = entry?.run ?? null;
  const isUnreadable = entry?.state === 'unreadable';
  const { data: manifest, isError } = useManifest(isUnreadable ? null : run);
  // (why it has no files: they cannot be read, or it failed before it wrote
  // any)
  const lacking =
    entry !== null && 'problem' in entry && (isUnreadable || isError) ? entry.problem : null;
  const products = manifest?.products ?? [];
  const pathOf = (kind: string) => {
    const product = products.find((p) => p.kind === kind);
    return product ? `${run}/${String(product.path)}` : null;
  };
  const version = manifest?.updated ?? '';
  const isRunning = entry !== null && isGoing(entry);
  const isStopped = entry?.state === 'stopped' || entry?.state === 'paused';
  const text = useFileText(isRunning ? null : pathOf('fit_result'), false, version);
  const result = useMemo(
    () => (text.data ? (JSON.parse(text.data) as FitResult) : null),
    [text.data],
  );
  const fitted = fittedConfig(products);
  const bestPath = fitted ? `${run}/${String(fitted.path)}` : null;
  const best = useFileOptions(bestPath).data;
  const config = useFileOptions(pathOf('config')).data;
  const { data: progress = NO_PROGRESS } = useRunProgress(isRunning || isStopped ? entry : null);
  const observations = useObservations(run, pathOf('setup'), best);
  if (entry === null || run === null) return null;
  return {
    entry,
    run,
    state: signOf(entry),
    isRunning,
    isReading:
      !isRunning &&
      lacking === null &&
      (manifest === undefined || text.isLoading || (bestPath !== null && best === undefined)),
    version,
    products,
    pathOf,
    result,
    failed: lacking ?? text.error?.message ?? null,
    config: isObject(config) ? config : null,
    bestPath,
    best: isObject(best) ? best : null,
    observations,
    progress,
    stopped: isStopped ? stoppedText(progress.points) : null,
  };
}

// The observations of a run, in their order: the name of each in the fit,
// as the recipe of its best fit has it, else that of its piece (see
// setup.json of the run: their files, that of the setup itself of those in
// place, which have none), and its type
function useObservations(
  run: string | null,
  setup: string | null,
  recipe: unknown,
): FitObservation[] {
  const text = useFileText(run === null ? null : setup);
  return useMemo(() => {
    const sources = text.data
      ? (JSON.parse(text.data) as { file?: string; observations?: (string | null)[] })
      : undefined;
    const items = isObject(recipe) ? itemsOf(recipe, 'observations') : [];
    return items.map((item, i) => {
      const file = sources?.observations?.[i];
      const isPiece = typeof file === 'string' && file !== sources?.file;
      const piece = isPiece ? (file.split('/').pop() ?? file).replace(/\.(yaml|json)$/, '') : null;
      return { name: item.name ?? piece, type: observationType(item.options) };
    });
  }, [text.data, recipe]);
}
