// The preferences of the user, e.g. the theme and the colour map. The server keeps them in the
// user's folder ~/.gbkfit, so they are the same for every project folder and port. What the page
// remembers in the browser (see lib/remember.ts) belongs to one address instead.
//
// The page loads the preferences before it starts (see main.tsx). When a preference changes, the
// server tells all open pages (see app/stream.ts). A value that is not valid, e.g. a theme that no
// longer exists, counts as not set.
import { useSyncExternalStore } from 'react';
import { call } from './client';
import type { Preferences } from './contract';

type Values = Preferences['values'];

let values: Values = {};
// The file of the preferences, and why they could not be read or saved
let status: { file: string | null; problem: string | null } = { file: null, problem: null };
// How many changes are on their way to the server, and why one of them failed. While a change is on
// its way, what the server says is older than what the page has.
let sending = 0;
let failure: string | null = null;
// The number of the newest state that the server has sent. An answer and an event can arrive in the
// wrong order.
let order = 0;
const followers = new Set<() => void>();

function take(next: Values, file: string | null = status.file): void {
  values = next;
  status = { file, problem: null };
  followers.forEach((onChange) => onChange());
}

function fail(problem: string): void {
  status = { ...status, problem };
  followers.forEach((onChange) => onChange());
}

const reason = (error: unknown) => (error instanceof Error ? error.message : String(error));

// Load the preferences from the server. If that fails, the page keeps the preferences that it has.
export async function loadPreferences(): Promise<void> {
  try {
    preferencesChanged(await call('get', '/preferences'));
  } catch (error) {
    fail(reason(error));
  }
}

// Take the preferences that the server has sent, unless the page has newer ones
export function preferencesChanged(next: Preferences): void {
  if (sending > 0 || next.order < order) return;
  order = next.order;
  take(next.values, next.file);
}

// Set a preference, or remove it with null. The page changes at once and tells the server. When the
// last change on its way is answered, the preferences are loaded again, because the answers can
// arrive in the wrong order and a change can fail.
export function setPreference(name: string, value: unknown): void {
  const next = { ...values };
  if (value === null) delete next[name];
  else next[name] = value;
  take(next);
  void send({ [name]: value });
}

async function send(changes: Record<string, unknown>): Promise<void> {
  sending += 1;
  try {
    await call('patch', '/preferences', { body: changes });
  } catch (error) {
    failure = reason(error);
  }
  sending -= 1;
  if (sending > 0) return;
  const why = failure;
  failure = null;
  await loadPreferences();
  if (why !== null) fail(why);
}

// The value of a preference, or the fallback if the preference is not set or not valid
export function preference<T>(name: string, valid: (value: unknown) => value is T, fallback: T): T {
  const value = values[name];
  return valid(value) ? value : fallback;
}

// Call a function whenever the preferences change. The returned function stops this.
export function followPreferences(onChange: () => void): () => void {
  followers.add(onChange);
  return () => followers.delete(onChange);
}

// The value of a preference, for a component that is drawn again when it changes
export function usePreference<T>(
  name: string,
  valid: (value: unknown) => value is T,
  fallback: T,
): T {
  const all = useSyncExternalStore(followPreferences, () => values);
  const value = all[name];
  return valid(value) ? value : fallback;
}

// Where the preferences are saved, and why they could not be read or saved
export function usePreferencesStatus() {
  return useSyncExternalStore(followPreferences, () => status);
}
