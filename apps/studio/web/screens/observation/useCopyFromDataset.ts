import { useQueryClient } from '@tanstack/react-query';
import { datasetSamplingQuery } from '@/entities/dataset/queries';
import { likeDataset } from '@/entities/observation/otherKind';
import type { EditedPiece } from '@/features/drafts/useEditedPiece';
import type { DatasetSampling } from '@/shared/api/contract';
import { objectAt, withKey, type Options, type Path } from '@/shared/lib/options';
import type { Problem } from '@/shared/lib/problems';
import { useStateOf } from '@/shared/lib/useStateOf';

// Copies what a dataset gives to an observation, into its options as they are once the
// dataset is read
export function useCopyFromDataset(
  project: string,
  { options, edit, defs }: Pick<EditedPiece, 'options' | 'edit' | 'defs'>,
) {
  const client = useQueryClient();
  // What went wrong, at the row of what was copied, until the next edit
  const [problem, setProblem] = useStateOf<Problem | null>(options, null);
  const copy = async (
    query: { dataset: string; type?: string },
    path: Path,
    changeOf: (given: DatasetSampling) => (options: Options) => Options,
  ) => {
    try {
      edit(changeOf(await client.fetchQuery(datasetSamplingQuery({ project, ...query }))));
    } catch (e) {
      const message = `${query.dataset}: ${(e as Error).message}`;
      setProblem({ severity: 'error', path, message });
    }
  };
  return {
    problem,
    // All that it gives
    copyAll: (dataset: string) =>
      copy({ dataset }, ['sampling'], (given) => (now) => likeDataset(now, given, defs)),
    // The beam of its data, as the PSF
    copyBeam: (dataset: string) =>
      copy({ dataset, type: String(options?.type) }, ['instrument', 'psf'], (given) => {
        const { psf, psf_problem: noBeam } = given;
        if (!psf) throw new Error(noBeam ?? 'the data have no beam');
        return (now) => withKey(now, 'instrument', { ...objectAt(now, 'instrument'), psf });
      }),
  };
}
