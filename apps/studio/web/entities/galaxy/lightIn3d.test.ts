import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { afterEach, expect, test, vi } from 'vitest';
import { finerQuery } from './lightIn3d';

const GALAXY = { project: 'a', content: {}, values: {}, part: null };
const STEPS = [128, 256].map((size) => ({ size, subpixels: 1 }));

afterEach(() => vi.unstubAllGlobals());

// Stub `fetch`, so that it answers each question with its size, and records the sizes
function answering() {
  const asked: number[] = [];
  const signals: AbortSignal[] = [];
  vi.stubGlobal('fetch', async (_: string, { body, signal }: RequestInit) => {
    const { size } = JSON.parse(body as string) as { size: number };
    signal!.throwIfAborted();
    asked.push(size);
    signals.push(signal!);
    return Response.json({ size });
  });
  return { asked, signals };
}

test('the steps come one after the other, and each is shown', async () => {
  const { asked } = answering();
  const client = new QueryClient();
  const shown: unknown[] = [];
  const stop = new QueryObserver(client, finerQuery(GALAXY, STEPS)).subscribe(
    ({ data }) => data !== undefined && data !== shown.at(-1) && shown.push(data),
  );
  await vi.waitFor(() => expect(shown).toHaveLength(2));
  stop();
  expect(asked).toEqual([128, 256]);
  expect(shown).toEqual([{ size: 128 }, { size: 256 }]);
});

test('when nothing uses the steps any more, they stop', async () => {
  const { asked, signals } = answering();
  const observer = new QueryObserver(new QueryClient(), finerQuery(GALAXY, STEPS));
  observer.subscribe(() => {})();
  await vi.waitFor(() => expect(signals[0].aborted).toBe(true));
  await new Promise((resolve) => setTimeout(resolve, 20));
  expect(asked).toEqual([128]);
});
