import { useMutation, useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import type { PrepRequest } from '@/entities/dataset/preparation';
import { call } from '@/shared/api/client';
import type { Preparation, PreparationRequest } from '@/shared/api/contract';
import { preparationsQuery } from '@/shared/api/streamed';
import { newId } from '@/shared/lib/ids';

// The last preparation of files that a screen started, and how it goes, as the events of the
// server tell. It is of the data it was started for (see dataKey): of others there is none;
// null: it is one whatever the data are by then.
export function usePreparing(project: string, data: string | null) {
  const start = useMutation({
    mutationFn: (body: PreparationRequest) => call('post', '/preparations', { body }),
  });
  const [begun, setBegun] = useState<{
    first: Preparation;
    request: string;
    data: string | null;
  } | null>(null);
  const started = begun?.data === data ? begun : null;
  const told = useQuery(preparationsQuery).data?.find(({ id }) => id === started?.first.id);
  // The server's answer can be here before the events tell of it
  const preparation = told ?? started?.first;
  const prepare = (request: PrepRequest, isPreview: boolean) =>
    start.mutate(
      { ...request, request_id: newId(), project, is_preview: isPreview },
      { onSuccess: (first) => setBegun({ first, request: JSON.stringify(request), data }) },
    );
  const forget = () => {
    start.reset();
    setBegun(null);
  };
  return {
    prepare,
    forget,
    preparation,
    // Whether it is what a request asks for
    isOf: (request: PrepRequest) => started?.request === JSON.stringify(request),
    running: start.isPending || preparation?.state === 'queued' || preparation?.state === 'running',
    error:
      start.error?.message ?? (preparation?.state === 'failed' ? lastWords(preparation, 6) : null),
  };
}

// The last lines of what a preparation that failed wrote, with why it did
function lastWords({ log_end: log, problem }: Preparation, count: number): string {
  const text = problem === null || log.includes(problem) ? log : `${log}\n${problem}`;
  return text.trim().split('\n').slice(-count).join('\n');
}
