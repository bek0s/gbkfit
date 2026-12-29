import { useMemo } from 'react';
import type { Defs } from '@/entities/library/schema';
import { useSchema } from '@/shared/api/queries';
import { kindInfo, type Kind, type KindInfo } from './dataset';

// A kind with the slots of its items (see kindInfo), once the library's
// schema is read
export function useKindInfo(kind: Kind | undefined): KindInfo | undefined {
  const defs = useSchema().data?.$defs as Defs | undefined;
  return useMemo(() => (kind && defs ? kindInfo(kind, defs) : undefined), [kind, defs]);
}
