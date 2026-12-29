// The draft of a lens of the project: its options and the properties of its
// parameters (by the names of the lens: e.g. sie_theta_e).
import { useDefs, useLibrary } from '@/entities/library/queries';
import { useDraft } from '@/features/drafts/useDraft';
import { useSaving } from '@/features/drafts/useSaving';
import { VALUED, withDefaultsOf } from '@/features/drafts/valued';
import { useLensDescription } from '@/shared/api/queries';
import { hasError } from '@/shared/lib/problems';

export function useLensDraft(project: string, name: string) {
  const draft = useDraft(project, { folder: 'lenses', name }, VALUED);
  const library = useLibrary();
  const defs = useDefs();
  const { data, isPlaceholderData } = useLensDescription(project, draft.value?.options);
  const params = data && !isPlaceholderData && !hasError(data.problems) ? data.parameters : null;
  return {
    ...useSaving(draft, params && withDefaultsOf(params)),
    value: draft.value,
    edit: draft.edit,
    isRead: draft.value !== undefined,
    error: draft.error ?? library.error,
    defs,
  };
}

export type LensDraft = ReturnType<typeof useLensDraft>;
