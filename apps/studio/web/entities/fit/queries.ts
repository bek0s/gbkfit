// What the library says of a fitter.
import { useQuery } from '@tanstack/react-query';
import type { Draft } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';

export const useFitterDescription = (fitter: Draft | null) =>
  useQuery(draftQuery('/descriptions/fitter', fitter));
