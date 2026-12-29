import { useMemo } from 'react';
import { useDefs } from '@/entities/library/queries';
import { kindInfo, type Kind, type KindInfo } from './dataset';

// A kind with the slots of its items (see kindInfo), once the library's
// schema is read
export function useKindInfo(kind: Kind | undefined): KindInfo | undefined {
  const defs = useDefs();
  return useMemo(() => (kind && defs ? kindInfo(kind, defs) : undefined), [kind, defs]);
}
