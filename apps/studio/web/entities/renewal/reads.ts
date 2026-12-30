// What the server reads of a project for what it works out: the pieces that a draft or a
// model names, by their folders, and the files of data. The page asks for most by their own
// options, as they are edited: these read what they name alone.
import { evaluatedBy, type Subject } from '@/entities/evaluation/queries';
import type { PieceFolder } from '@/entities/project/projectIndex';
import { isOfDraft, type DraftPath } from '@/shared/api/drafts';

/** The files of data, which any options can name. */
export const DATA = 'data';

type Folders = readonly PieceFolder[];

const NONE: Folders = [];
const OF_SETUP: Folders = [
  'galaxies',
  'lenses',
  'observations',
  'psfs',
  'lsfs',
  'noise',
  'datasets',
  'fitters',
  'params',
];
// Itself, as it can be asked for by its name
const OF_OBSERVATION: Folders = ['observations', 'psfs', 'lsfs', 'noise', 'datasets'];
// The lines that the setups declare
const OF_GALAXY: Folders = ['setups'];

const BY_DRAFT: Record<DraftPath, Folders> = {
  '/descriptions/data-file': NONE,
  '/descriptions/dataset': NONE,
  '/descriptions/dataset-values': NONE,
  '/descriptions/dataset-sampling': ['datasets'],
  '/descriptions/fitter': NONE,
  '/descriptions/galaxy': OF_GALAXY,
  '/descriptions/galaxy-values': OF_GALAXY,
  '/descriptions/lens': NONE,
  '/descriptions/lsf': NONE,
  '/descriptions/noise': NONE,
  '/descriptions/observation': [...OF_OBSERVATION, 'setups'],
  '/descriptions/psf': NONE,
  '/descriptions/setup': OF_SETUP,
  '/renders/dataset-thumbnail': ['datasets'],
  '/renders/galaxy-curves': NONE,
  '/renders/galaxy-extra': NONE,
  '/renders/galaxy-maps': NONE,
  '/renders/galaxy-volume': NONE,
  '/renders/lens': NONE,
  '/renders/lsf': NONE,
  '/renders/psf': NONE,
  '/renders/regions': [...OF_OBSERVATION, 'setups'],
  '/renders/setup-curves': OF_SETUP,
};

// A run has all that it is of
const BY_MODEL: Record<Exclude<Subject['kind'], 'run'>, Folders> = {
  setup: OF_SETUP,
  galaxy: NONE,
  'galaxy-through': OF_OBSERVATION,
};

/**
 * Whether what is kept by a key is worked out of any of some folders of a project, or of its
 * files of data (DATA).
 */
export function isMadeOf(
  queryKey: readonly unknown[],
  project: string,
  changed: ReadonlySet<PieceFolder | typeof DATA>,
): boolean {
  const reads = readsOf(queryKey, project);
  return reads !== null && (changed.has(DATA) || reads.some((folder) => changed.has(folder)));
}

// Null: nothing of the project
function readsOf(queryKey: readonly unknown[], project: string): Folders | null {
  if (isOfDraft(queryKey)) {
    const [, path, body] = queryKey;
    return body?.project === project ? BY_DRAFT[path] : null;
  }
  const model = evaluatedBy(queryKey);
  return model === null || model.kind === 'run' || model.project !== project
    ? null
    : BY_MODEL[model.kind];
}
