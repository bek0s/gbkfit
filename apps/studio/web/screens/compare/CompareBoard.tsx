// The pictures of a comparison (see Board). They show the best fits of its results, each in its
// colour, against a dataset that they fitted, evaluated in the same way as in the fits. If the
// results fitted several datasets, one is shown at a time, and the bar has the choice.
//
// The other views are the curves of the first galaxy of each result along its radius, a table of
// the merits, and a table of the values (see tables.tsx).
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

// `name` is the name of the comparison. The names of the exported files start with it.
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
  // The dataset that is shown. It is the first until the user chooses one.
  const [chosen, setChosen] = useState<string | null>(null);
  const dataset = chosen !== null && datasets.includes(chosen) ? chosen : (datasets[0] ?? '');
  const known = useKnown(results, dataset, board.view === 'merits');
  const every = known.filter((k) => observationOf(k.result, dataset) !== undefined);
  const shown = every.filter((k) => !k.result.isHidden);
  const ready = shown.filter(
    ({ evaluation: { data, isPlaceholderData } }) => data && !isPlaceholderData,
  );
  // Only results on the same grid as the first are drawn. They are of the same dataset, but a
  // result can have it on another grid.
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
      // These views appear once the kind of the observation is known, as the views of its pictures
      // come before them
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

// The families of curves of the components. `log` says whether the axis of a family is logarithmic.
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
  // The radii of the plot are those of the curves that reach farthest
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

// The curves of a family for the components of a result, in the colour of the result. Curves along
// a direction are left out. Each curve has the name of its result as files have it, e.g. 'fit-run1
// rotation_disk'.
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
