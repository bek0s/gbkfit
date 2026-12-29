// The pixels or the channels that a block of the project gives a response to be
// drawn on, as the model draws it there.
import { kept, restIn } from '@/entities/dataset/arrays';
import { useDataFile } from '@/entities/dataset/files';
import { kindOfType } from '@/entities/dataset/kinds';
import { draftOfDataset } from '@/entities/dataset/options';
import { useKindInfo } from '@/entities/dataset/useKindInfo';
import { objectAt, textAt } from '@/entities/observation/observationOptions';
import { useObservationDescription } from '@/entities/observation/queries';
import { usePiece } from '@/entities/piece/queries';
import type { DopplerConvention, Medium, Reading, SpectralKind } from '@/shared/api/contract';
import { GRID_WORDS, type Family, type GridSource, type Step } from './drawnOn';

export interface Grid {
  step: Step;
  // The rest of its spectral axis, e.g. '6562.8 Angstrom'
  rest: string | null;
  isPending: boolean;
  // Why its step is not known, also while it is read
  problem: string | null;
}

const NO_GRID: Grid = { step: null, rest: null, isPending: false, problem: null };

const reading = (name: string): Grid => ({
  ...NO_GRID,
  isPending: true,
  problem: `Reading ${name}…`,
});

export function useGrid(project: string, family: Family, of: GridSource | null): Grid {
  const nameIn = (source: GridSource['source']) => (of?.source === source ? of.name : null);
  const ofObservation = useObservationGrid(project, family, nameIn('observation'));
  const ofDataset = useDatasetGrid(project, family, nameIn('dataset'));
  return of?.source === 'dataset' ? ofDataset : ofObservation;
}

// Of an observation: the pixels of its field, or its channels, as the library
// samples it
function useObservationGrid(project: string, family: Family, name: string | null): Grid {
  const piece = usePiece(project, 'observations', name);
  const options = piece.data?.content;
  const described = useObservationDescription(options ? { project, content: options } : null);
  if (name === null) return NO_GRID;
  if (piece.isLoading || described.isLoading) return reading(name);
  if (options === undefined) return { ...NO_GRID, problem: `Cannot read ${name}` };
  const { field = null, channels = null } = described.data?.sampling ?? {};
  const step: Step =
    family === 'psf' ? field && field.pixel_scale : channels && [Math.abs(channels.width)];
  return {
    step,
    rest: textAt(objectAt(options, 'spectral'), 'rest'),
    isPending: false,
    problem:
      step !== null
        ? null
        : described.error
          ? `${name}: ${described.error.message}`
          : `${name} gives no ${GRID_WORDS[family].parts}`,
  };
}

// Of a dataset: those that the header of the file of its data gives, read as the
// dataset reads it; of moment maps, those of its first map
function useDatasetGrid(project: string, family: Family, name: string | null): Grid {
  const piece = usePiece(project, 'datasets', name);
  const dataset = piece.data?.content;
  const kind = useKindInfo(kindOfType(dataset?.type));
  const data =
    kind && dataset
      ? Object.values(draftOfDataset(kind, dataset, project).items)[0]?.files.data
      : undefined;
  const spectral = objectAt(dataset ?? {}, 'spectral');
  const given = (option: string) => textAt(spectral, option) ?? undefined;
  const as: Reading = {
    spectral: {
      rest: given('rest'),
      convention: given('convention') as DopplerConvention | undefined,
      kind: given('kind') as SpectralKind | undefined,
      unit: given('unit'),
      medium: given('medium') as Medium | undefined,
    },
  };
  const file = useDataFile(data?.file ?? null, as);
  if (name === null) return NO_GRID;
  if (piece.isLoading || file.isLoading) return reading(name);
  const arrays = file.data?.arrays ?? [];
  const array =
    arrays.find((each) => each.name === data?.array || each.index === data?.array) ?? arrays.at(0);
  const { pixel_scale: pixels = null, velocities = null } = array ?? {};
  const step: Step =
    family === 'psf' ? pixels && pixels.map(Math.abs) : velocities && [Math.abs(velocities.width)];
  const isFlat = family === 'lsf' && array !== undefined && kept(array).length < 3;
  return {
    step,
    rest: (array && restIn(array)) ?? given('rest') ?? null,
    isPending: false,
    problem:
      step !== null
        ? null
        : isFlat
          ? `${name} has no spectral axis`
          : `The header of ${name} gives no ${GRID_WORDS[family].parts}${array?.is_velocity_ambiguous ? ' (its velocities: radio or optical?)' : ''}`,
  };
}
