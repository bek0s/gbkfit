import { useProject, useReferences } from '@/entities/project/queries';
import type { PieceFolder } from '@/shared/api/contract';

// The observations of the project in two lists: the ones that use a response, and all others
export function useObservationsWith(
  project: string,
  folder: PieceFolder,
  name: string,
): { users: string[]; others: string[] } {
  const observations = useProject(project).data?.names.observations ?? [];
  const references = useReferences(project, folder, name) ?? [];
  const uses = (observation: string) =>
    references.some((each) => each.folder === 'observations' && each.name === observation);
  return {
    users: observations.filter(uses),
    others: observations.filter((each) => !uses(each)),
  };
}
