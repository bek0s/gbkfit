// The pixels or channels that a piece of the project gives for the drawing of a response. A model
// draws the response on the same ones.
import { kept, restIn } from '@/entities/dataset/arrays';
import { useDatasetDescription } from '@/entities/dataset/queries';
import { useObservationDescription } from '@/entities/observation/queries';
import { usePiece } from '@/entities/piece/queries';
import { objectAt, textAt } from '@/shared/lib/options';
import { GRID_WORDS, type Family, type GridSource, type GridStep } from './drawnOn';

export interface Grid {
  step: GridStep;
  // The rest of the spectral axis of the piece, e.g. '6562.8 Angstrom'
  rest: string | null;
  isPending: boolean;
  // Why the step is not known, also while the piece is read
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

// The pixels or the channels of an observation, from the sampling that the library describes
function useObservationGrid(project: string, family: Family, name: string | null): Grid {
  const piece = usePiece(project, 'observations', name);
  const options = piece.data?.content;
  const described = useObservationDescription(options ? { project, content: options } : null);
  if (name === null) return NO_GRID;
  if (piece.isLoading) return reading(name);
  if (options === undefined) return { ...NO_GRID, problem: `Cannot read ${name}` };
  if (!described.isCurrent) return reading(name);
  const { field = null, channels = null } = described.data?.sampling ?? {};
  const step: GridStep =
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

// The pixels or the channels of a dataset, from the header of its data. A dataset of moment maps
// has several files, and the header is that of the first map.
function useDatasetGrid(project: string, family: Family, name: string | null): Grid {
  const piece = usePiece(project, 'datasets', name);
  const options = piece.data?.content;
  const described = useDatasetDescription(options ? { project, content: options } : null);
  if (name === null) return NO_GRID;
  if (piece.isLoading) return reading(name);
  if (options === undefined) return { ...NO_GRID, problem: `Cannot read ${name}` };
  if (!described.isCurrent) return reading(name);
  const file = described.data?.files.find(({ option }) => option.at(-1) === 'data');
  const array = file?.array;
  const unread = described.error?.message ?? file?.problem;
  const { pixel_scale: pixels = null, velocities = null } = array ?? {};
  const step: GridStep =
    family === 'psf' ? pixels && pixels.map(Math.abs) : velocities && [Math.abs(velocities.width)];
  const isFlat = family === 'lsf' && array && kept(array).length < 3;
  return {
    step,
    rest: (array && restIn(array)) ?? textAt(objectAt(options, 'spectral'), 'rest'),
    isPending: false,
    problem:
      step !== null
        ? null
        : unread
          ? `${name}: ${unread}`
          : isFlat
            ? `${name} has no spectral axis`
            : `The header of ${name} gives no ${GRID_WORDS[family].parts}${array?.is_velocity_ambiguous ? ' (its velocities: radio or optical?)' : ''}`,
  };
}
