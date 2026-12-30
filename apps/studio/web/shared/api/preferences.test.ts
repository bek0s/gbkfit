import { expect, it, vi } from 'vitest';
import { call } from './client';
import { loadPreferences, preference, preferencesChanged, setPreference } from './preferences';

vi.mock('./client', () => ({ call: vi.fn() }));

const isText = (value: unknown): value is string => typeof value === 'string';
const theme = () => preference('theme', isText, 'none');
let changes = 0;
const answer = (values: Record<string, unknown>, order = changes) => ({
  values,
  order,
  file: 'preferences.json',
});

// Stub a server that keeps preferences. Each change waits until its function in the returned list
// is called, and fails if that function is given an error.
function serving(kept: Record<string, unknown>) {
  const waiting: ((error?: Error) => void)[] = [];
  vi.mocked(call).mockImplementation(((method: string, _: string, given: { body: object }) => {
    if (method === 'get') return Promise.resolve(answer({ ...kept }));
    return new Promise((resolve, reject) => {
      waiting.push((error) => {
        if (error) return reject(error);
        Object.assign(kept, given.body);
        changes += 1;
        resolve(answer({ ...kept }));
      });
    });
  }) as never);
  return waiting;
}

it('a change that is not kept is undone', async () => {
  const waiting = serving({ theme: 'first' });
  await loadPreferences();
  setPreference('theme', 'second');
  expect(theme()).toBe('second');
  waiting[0](new Error('the disk is full'));
  await vi.waitFor(() => expect(theme()).toBe('first'));
});

it('what the server has counts once the last change is answered, in whatever order', async () => {
  const waiting = serving({ theme: 'first' });
  await loadPreferences();
  setPreference('theme', 'second');
  setPreference('theme', 'third');
  waiting[1]();
  await Promise.resolve();
  preferencesChanged(answer({ theme: 'second' }));
  expect(theme()).toBe('third');
  waiting[0]();
  await vi.waitFor(() => expect(theme()).toBe('second'));
});

it('what is told late does not undo what was set after it', async () => {
  const waiting = serving({ theme: 'first' });
  await loadPreferences();
  const before = changes;
  setPreference('theme', 'second');
  waiting[0]();
  await vi.waitFor(() => expect(call).toHaveBeenLastCalledWith('get', '/preferences'));
  await Promise.resolve();
  preferencesChanged(answer({ theme: 'first' }, before));
  expect(theme()).toBe('second');
});
