// Queries side by side: each that asks nothing (e.g. of no path) has a key
// of its own, for they would all have the same
export function keyed<Q extends { queryKey: readonly unknown[]; enabled?: boolean }>(
  queries: Q[],
): Q[] {
  return queries.map((query, i) =>
    query.enabled === false ? { ...query, queryKey: ['none', i] } : query,
  );
}
