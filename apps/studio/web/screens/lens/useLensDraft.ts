// The draft of a lens of the project: its options and the properties of its
// parameters (by the names of the lens: e.g. sie_theta_e).
import type { Defs } from '@/entities/library/schema';
import { useDraft } from '@/features/drafts/useDraft';
import { useSaving } from '@/features/drafts/useSaving';
import { VALUED, withDefaultsOf } from '@/features/drafts/valued';
import { useLensDescription, useSchema } from '@/shared/api/queries';
import { hasError } from '@/shared/lib/problems';

export function useLensDraft(project: string, name: string) {
  const draft = useDraft(project, { folder: 'lenses', name }, VALUED);
  const schema = useSchema();
  const { data, isPlaceholderData } = useLensDescription(project, draft.value?.options);
  const params = data && !isPlaceholderData && !hasError(data.problems) ? data.parameters : null;
  return {
    ...useSaving(draft, params && withDefaultsOf(params)),
    value: draft.value,
    edit: draft.edit,
    isRead: draft.isRead,
    error: draft.error ?? schema.error,
    defs: schema.data?.$defs as Defs | undefined,
  };
}

export type LensDraft = ReturnType<typeof useLensDraft>;
