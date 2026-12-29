// The pictures of a comparison (see Board): the best fits of its results,
// each in its colour, against a dataset that they fitted, evaluated as the
// fits evaluate them; of results of several datasets, one at a time, chosen
// in the bar of the tools. Its other views: the curves of the first galaxy
// of each result along its radius, and the tables of their merits and of
// their values (see tables).
import { useState } from 'react';
import { Board, type OwnView } from '@/features/board/Board';
import { changes, CurvesView, type CurvePlotted } from '@/features/board/CurvesView';
import { withBands, type FitCurves } from '@/features/board/fitCurves';
import { itemArrays, kindOfType, type BoardModel } from '@/features/board/model';
import { PickTool, useBoardState } from '@/features/board/parts';
import { useRunCurves } from '@/shared/api/queries';
import { problemText } from '@/shared/lib/problems';
import type { Curve } from '@/shared/plot/CurvePlot';
import {
  chi2On,
  observationOf,
  typeOfDataset,
  useKnown,
  type CompareResult,
  type Known,
} from './results';
import { MeritsTable, ValuesTable } from './tables';

// (name: of the comparison, which its files are named after)
export function CompareBoard({
  name,
  datasets,
  results,
}: {
  name: string;
  datasets: string[];
  results: CompareResult[];
}) {
  const [board, onBoard] = useBoardState();
  // (the dataset shown: the first, until one is chosen)
  const [chosen, setChosen] = useState<string | null>(null);
  const dataset = chosen !== null && datasets.includes(chosen) ? chosen : (datasets[0] ?? '');
  const known = useKnown(results, dataset, board.view === 'merits');
  const every = known.filter((k) => observationOf(k.result, dataset) !== undefined);
  const shown = every.filter((k) => !k.result.isHidden);
  const ready = shown.filter(
    (k) =>
      k.observed.data &&
      k.observed.data.observation === observationOf(k.result, dataset) &&
      k.observed.data.path === k.best,
  );
  // (all on the grid of the first: the same dataset)
  const gridOf = (k: Known) =>
    k.observed.data!.arrays.find((array) => array.kind === 'model')?.shape.join();
  const drawn = ready.filter((k) => gridOf(k) === gridOf(ready[0]));
  const models = drawn.map((k): BoardModel => ({
    key: k.result.run,
    name: k.result.short,
    colour: k.result.colour,
    chi2: chi2On(k, dataset),
    observed: k.observed.data!,
    items: itemArrays(k.observed.data!),
  }));
  const kind = kindOfType(typeOfDataset(every, dataset));
  const isBusy = shown.some((k) => k.observed.isFetching);
  const own: OwnView[] = [
    {
      value: 'curves',
      label: 'Curves',
      content: <CompareCurves known={known.filter((k) => !k.result.isHidden)} name={name} />,
    },
    {
      value: 'merits',
      label: 'Merits',
      content: <MeritsTable known={known} datasets={datasets} name={name} />,
    },
    {
      value: 'values',
      label: 'Values',
      content: <ValuesTable known={known} datasets={datasets} name={name} />,
    },
  ];
  return (
    <Board
      label="The pictures"
      kind={kind}
      models={models}
      several
      state={board}
      onState={onBoard}
      of={dataset}
      name={[name, ...(datasets.length > 1 ? [dataset] : [])].join('-')}
      first={
        datasets.length > 1 && (
          <PickTool
            label="The dataset"
            text={dataset}
            entries={datasets.map((each) => {
              const count = known.filter((k) => observationOf(k.result, each) !== undefined).length;
              return {
                label: each,
                description: `${count} ${count === 1 ? 'result' : 'results'}`,
                current: each === dataset,
                onClick: () => setChosen(each),
              };
            })}
          />
        )
      }
      // (once it is known what the pictures are of, so that they come first)
      own={kind === null && known.some((k) => k.recipe === null && k.best !== null) ? [] : own}
      alerts={[
        ...shown.flatMap((k) =>
          k.observed.error
            ? [`${k.result.short}: ${k.observed.error.message}`]
            : k.best === null && k.fit !== null
              ? [`${k.result.short}: its run has no best fit`]
              : [],
        ),
        ...ready
          .filter((k) => !drawn.includes(k))
          .map((k) => `${k.result.short}: its grid is not that of the others`),
        ...drawn.flatMap((k) =>
          k.observed.data!.notes.map((note) => `${k.result.short}: ${problemText(note)}`),
        ),
      ]}
      isBusy={isBusy}
      empty={
        shown.length === 0 && every.length > 0
          ? 'Every result is hidden'
          : isBusy
            ? 'Evaluating the models…'
            : 'No picture'
      }
    />
  );
}

// ---------------------------------------------------------------------------
// The curves

// The curves of each kind, by the prefix of the names of the functions of
// the components (see the server's /views/run-curves), its title, its unit
// and whether on a logarithmic axis
const FAMILIES = [
  { prefix: 'rotation', title: 'Rotation', unit: 'km/s', log: false },
  { prefix: 'dispersion', title: 'Dispersion', unit: 'km/s', log: false },
  { prefix: 'density', title: 'Light', unit: '', log: true },
];

function CompareCurves({ known, name }: { known: Known[]; name: string }) {
  const fitted = known.filter((k) => k.fit !== null);
  const curves = useRunCurves(fitted.map((k) => k.result.run));
  const infos = fitted.flatMap((k, i) =>
    curves[i].data ? [{ result: k.result, info: curves[i].data }] : [],
  );
  // (the radii of the plot: of the curves reaching farthest)
  const farthest = (radius: (number | null)[]) => radius.at(-1) ?? 0;
  const radius = infos.reduce<(number | null)[]>(
    (most, { info }) =>
      farthest(info.curves.radius ?? []) > farthest(most) ? info.curves.radius : most,
    [],
  );
  const plots: CurvePlotted[] = FAMILIES.map(({ prefix, ...family }) => ({
    ...family,
    curves: infos.flatMap(({ result, info }) => curvesOf(info, prefix, result)),
  }));
  return (
    <CurvesView
      plots={plots}
      radius={radius}
      name={`${name}-curves`}
      alerts={fitted.flatMap((k, i) =>
        curves[i].error ? [`${k.result.short}: ${curves[i].error.message}`] : [],
      )}
      empty={
        known.length === 0
          ? 'Every result is hidden'
          : known.some((k) => !k.isRead) || curves.some((c) => c.isFetching)
            ? 'Reading the curves…'
            : 'No curves along the radius'
      }
    />
  );
}

// The curves of a kind of the components of a result, in its colour, each
// named after the result, as files name it (e.g. 'fit-run1 rotation_disk')
function curvesOf(info: FitCurves, prefix: string, result: CompareResult): Curve[] {
  const names = Object.keys(info.curves).filter(
    (name) => (name === prefix || name.startsWith(`${prefix}_`)) && !name.includes(':'),
  );
  const curves = names.map((name): Curve => ({
    name,
    label: names.length > 1 ? `${result.short}, ${name.slice(prefix.length + 1)}` : result.short,
    colour: result.colour,
    values: info.curves[name],
    radius: info.curves.radius,
  }));
  return withBands(curves, info)
    .filter(changes)
    .map((curve) => ({ ...curve, name: `${result.name} ${curve.name}` }));
}
