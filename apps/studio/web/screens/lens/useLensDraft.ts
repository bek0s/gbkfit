// The draft of a lens of the project: its options and the properties of its
// parameters (by the names of the lens: e.g. sie_theta_e).
import { useLensDescription } from '@/entities/lens/queries';
import { useDefs, useLibrary } from '@/entities/library/queries';
import { useDraft } from '@/features/drafts/useDraft';
import { useSaving } from '@/features/drafts/useSaving';
import { VALUED, withDefaultsOf } from '@/features/drafts/valued';
import { hasError } from '@/shared/lib/problems';

export function useLensDraft(project: string, name: string) {
  const draft = useDraft(project, { folder: 'lenses', name }, VALUED);
  const library = useLibrary();
  const defs = useDefs();
  const options = draft.value?.options;
  const { data, isPlaceholderData } = useLensDescription(
    options ? { project, content: options } : null,
  );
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
