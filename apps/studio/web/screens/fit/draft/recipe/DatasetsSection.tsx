import {
  datasetOf,
  freeObservation,
  withDataset,
  withDatasetAdded,
  withDatasetsSwapped,
} from '@/entities/fit/recipe/datasets';
import { IN_PLACE, itemLabel, itemsOf, type RecipeItem } from '@/entities/fit/recipe/items';
import { titled } from '@/entities/library/schema';
import { usePiece } from '@/entities/piece/queries';
import { DatasetThumbnail } from '@/features/viewers/DatasetThumbnail';
import { isObject, type Options } from '@/shared/lib/options';
import { Select } from '@/shared/ui/field/Select';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { AddMenu, nothingToAdd } from '@/shared/ui/sheet/AddMenu';
import { PartsSection } from '@/shared/ui/sheet/Part';
import { Fact, Row } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useRecipe } from './context';
import { anotherOf, MARK, RecipePart } from './RecipePart';
import { useComing } from './useComing';
import { gridText } from './words';

// The datasets of the fit, each with the observation that it is compared with. A new dataset goes
// to the first observation without one. An observation without a dataset is a model alone.
export function DatasetsSection() {
  const { setup, isFixed } = useRecipe();
  const count = itemsOf(setup, 'observations').length;
  const paired = Array.from({ length: count }, (_, i) => i).filter(
    (i) => datasetOf(setup, i) !== null,
  );
  return (
    <ProblemField path={['datasets']} label="The datasets">
      <PartsSection title="Datasets" empty={paired.length === 0} add={!isFixed && <AddDataset />}>
        {paired.map((i) => (
          <DatasetPart key={i} index={i} />
        ))}
      </PartsSection>
    </ProblemField>
  );
}

function AddDataset() {
  const { setup, edit, pieces } = useRecipe();
  const coming = useComing();
  const all = pieces.datasets ?? [];
  const observations = itemsOf(setup, 'observations');
  const free = freeObservation(setup);
  const isFirst = observations.every((_, i) => datasetOf(setup, i) === null);
  const add = (name: string, { piece, options }: RecipeItem) => {
    const change = (now: Options) => withDatasetAdded(now, name);
    if (isFirst) void coming(piece ?? options ?? {}, change);
    else edit(change);
  };
  const entries = (): MenuEntry[] => {
    if (observations.length === 0) return nothingToAdd('Add an observation first');
    if (free === null) return nothingToAdd('Each observation has its dataset');
    if (all.length === 0) return nothingToAdd('No datasets yet');
    const description =
      observations.length > 1 ? `Compared with ${itemLabel(observations[free])}` : undefined;
    return all.map((name) => ({
      label: name,
      description,
      onClick: () => add(name, observations[free]),
    }));
  };
  return <AddMenu label="Add a dataset" entries={entries()} />;
}

// The dataset of the observation at an index
function DatasetPart({ index }: { index: number }) {
  const { project, setup, edit, pieces, description } = useRecipe();
  const all = pieces.datasets ?? [];
  const observations = itemsOf(setup, 'observations');
  const dataset = datasetOf(setup, index);
  const name = typeof dataset === 'string' ? dataset : IN_PLACE;
  const piece = all.find((each) => each === dataset) ?? null;
  const sampling = description?.observations[index];
  return (
    <RecipePart
      folder="datasets"
      kind="dataset"
      name={name}
      piece={piece}
      type={sampling ? gridText(sampling) : ''}
      picture={
        <DatasetThumbnail
          project={project}
          dataset={typeof dataset === 'string' || isObject(dataset) ? dataset : null}
          label={name}
          size={MARK}
        />
      }
      path={['datasets', index]}
      menu={[
        ...anotherOf('dataset', all, piece, (other) =>
          edit((now) => withDataset(now, index, other)),
        ),
        { label: 'Remove', onClick: () => edit((now) => withDataset(now, index, null)) },
      ]}
    >
      <DatasetKind dataset={dataset} />
      <Row
        label="Compared with"
        about="The observation of the model that sees what it is compared with"
        control={
          <Select
            label="The observation it is compared with"
            value={index}
            options={observations.map((observation, i) => ({
              value: i,
              label: itemLabel(observation),
              description:
                i === index || datasetOf(setup, i) === null
                  ? undefined
                  : 'Gives its dataset in return',
            }))}
            disabled={observations.length < 2}
            onChange={(other) => edit((now) => withDatasetsSwapped(now, index, other))}
          />
        }
      />
    </RecipePart>
  );
}

// The title that the library gives to the type of a dataset
function DatasetKind({ dataset }: { dataset: unknown }) {
  const { project, defs } = useRecipe();
  const name = typeof dataset === 'string' ? dataset : null;
  const piece = usePiece(project, 'datasets', name).data;
  const options = name === null ? dataset : piece?.content;
  return isObject(options) && typeof options.type === 'string' ? (
    <Fact label="Kind">{titled(defs, 'dataset', options.type).label}</Fact>
  ) : null;
}
