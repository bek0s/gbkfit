// The pictures of a comparison (see Board): the best fits of its results,
// each in its colour, against a dataset that they fitted, evaluated as the
// fits evaluate them; of results of several datasets, one at a time, chosen
// in the bar of the tools. Its other views: the curves of the first galaxy
// of each result along its radius, and the tables of their merits and of
// their values (see tables).
import { useState } from 'react';
import { curvesOf, drawnAs } from '@/entities/galaxy/curves';
import { useRunCurves } from '@/entities/run/queries';
import { Board, type OwnView } from '@/features/board/Board';
import { changes, CurvesView, type CurvePlotted } from '@/features/board/views/CurvesView';
import { boardKindOfType, type BoardModel } from '@/features/board/models';
import { useBoardState } from '@/features/board/state';
import type { SetupCurves } from '@/shared/api/contract';
import type { Curve } from '@/shared/plot/curves';
import { ToolMenu } from '@/shared/ui/view/ToolBar';
import {
  chi2On,
  observationOf,
  typeOfDataset,
  useKnown,
  type CompareResult,
  type Known,
} from './results';
import { MeritsTable, ComparedValuesTable } from './tables';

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
    ({ evaluation: { data, isPlaceholderData } }) => data && !isPlaceholderData,
  );
  // (all on the grid of the first: the same dataset)
  const gridOf = (k: Known) => k.evaluation.data!.items[0]?.shape.join();
  const drawn = ready.filter((k) => gridOf(k) === gridOf(ready[0]));
  const models = drawn.map((k): BoardModel => ({
    key: k.result.run.id,
    name: k.result.short,
    colour: k.result.colour,
    chi2: chi2On(k, dataset),
    evaluated: k.evaluation.data!,
  }));
  const kind = boardKindOfType(typeOfDataset(every, dataset));
  const isBusy = shown.some((k) => k.evaluation.isFetching);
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
      content: <ComparedValuesTable known={known} datasets={datasets} name={name} />,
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
          <ToolMenu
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
      own={kind === null && known.some((k) => !k.isRead) ? [] : own}
      alerts={[
        ...shown.flatMap((k) =>
          k.evaluation.error
            ? [`${k.result.short}: ${k.evaluation.error.message}`]
            : k.fit !== null && k.detail?.best_fit_recipe === null
              ? [`${k.result.short}: its run has no best fit`]
              : [],
        ),
        ...ready
          .filter((k) => !drawn.includes(k))
          .map((k) => `${k.result.short}: its grid is not that of the others`),
        ...drawn.flatMap((k) =>
          k.evaluation.data!.problems.map(({ message }) => `${k.result.short}: ${message}`),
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

// The families of curves of the components, each with its title, its unit
// and whether it is on a logarithmic axis
const FAMILIES = [
  { family: 'rotation', title: 'Rotation', unit: 'km/s', log: false },
  { family: 'dispersion', title: 'Dispersion', unit: 'km/s', log: false },
  { family: 'density', title: 'Light', unit: '', log: true },
];

function CompareCurves({ known, name }: { known: Known[]; name: string }) {
  const fitted = known.filter((k) => k.fit !== null);
  const curves = useRunCurves(fitted.map((k) => k.result.run));
  const infos = fitted.flatMap((k, i) =>
    curves[i].data ? [{ result: k.result, info: curves[i].data }] : [],
  );
  // (the radii of the plot: of the curves reaching farthest)
  const farthest = (radii: number[]) => radii.at(-1) ?? 0;
  const radius = infos.reduce<number[]>(
    (most, { info: { radii } }) => (farthest(radii) > farthest(most) ? radii : most),
    [],
  );
  const plots: CurvePlotted[] = FAMILIES.map(({ family, ...plot }) => ({
    ...plot,
    curves: infos.flatMap(({ result, info }) => curvesOfResult(info, family, result)),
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

// The curves of a family of the components of a result (but those along a
// direction), in its colour, each named after the result, as files name it
// (e.g. 'fit-run1 rotation_disk')
function curvesOfResult(
  { curves, radii }: SetupCurves,
  family: string,
  result: CompareResult,
): Curve[] {
  const own = curvesOf(curves, family).filter(({ direction }) => direction === null);
  return own
    .map((curve): Curve => {
      const drawn = drawnAs(curve);
      return {
        ...drawn,
        name: `${result.name} ${drawn.name}`,
        label: own.length > 1 ? `${result.short}, ${curve.component ?? ''}` : result.short,
        colour: result.colour,
        radius: radii,
      };
    })
    .filter(changes);
}
