import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import type { PrepRequest } from '@/entities/dataset/preparation';
import { usePrepareFiles } from '@/entities/dataset/preparations';
import type { Preparation } from '@/shared/api/contract';
import { preparationsQuery } from '@/shared/api/streamed';
import { isSame } from '@/shared/lib/same';

// The last preparation that a screen started, with its state from the events of the server. `data`
// is the key of the present data (see dataKey). There is no preparation if the last one was started
// for other data. With null, the last preparation is used whatever the data are.
export function usePreparing(project: string, data: string | null) {
  const start = usePrepareFiles(project);
  const [begun, setBegun] = useState<{
    first: Preparation;
    request: PrepRequest;
    data: string | null;
  } | null>(null);
  const started = begun?.data === data ? begun : null;
  const told = useQuery(preparationsQuery).data?.find(({ id }) => id === started?.first.id);
  // The answer of the server can arrive before the first event of the preparation
  const preparation = told ?? started?.first;
  const prepare = (request: PrepRequest, isPreview: boolean) =>
    start.mutate(
      { request, isPreview },
      { onSuccess: (first) => setBegun({ first, request, data }) },
    );
  const forget = () => {
    start.reset();
    setBegun(null);
  };
  // The last request, if its preparation failed, and the reason
  const failed = start.error
    ? { request: start.variables.request, why: start.error.message }
    : started !== null && preparation?.state === 'failed'
      ? { request: started.request, why: lastWords(preparation, 6) }
      : null;
  return {
    prepare,
    forget,
    preparation,
    // Whether the preparation was started with this request
    isOf: (request: PrepRequest) => isSame(started?.request, request),
    running: start.isPending || preparation?.state === 'queued' || preparation?.state === 'running',
    failed,
  };
}

// The last lines of the log of a failed preparation. The problem is added if the log does not have
// it.
function lastWords({ log_end: log, problem }: Preparation, count: number): string {
  const text = problem === null || log.includes(problem) ? log : `${log}\n${problem}`;
  return text.trim().split('\n').slice(-count).join('\n');
}
