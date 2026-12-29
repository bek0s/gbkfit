// What the library says of a lens.
import { useQuery } from '@tanstack/react-query';
import type { Draft } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';

export const useLensDescription = (lens: Draft | null) =>
  useQuery(draftQuery('/descriptions/lens', lens));
