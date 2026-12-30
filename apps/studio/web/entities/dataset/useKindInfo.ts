import { useMemo } from 'react';
import { useDefs } from '@/entities/library/queries';
import { kindInfo, type DatasetKind, type KindInfo } from './kinds';

// A kind with its slots (see kindInfo); undefined until the library's schema is read
export function useKindInfo(kind: DatasetKind | undefined): KindInfo | undefined {
  const defs = useDefs();
  return useMemo(() => (kind && defs ? kindInfo(kind, defs) : undefined), [kind, defs]);
}
