// The dock with the views of a galaxy. A view is a pane that can be dragged beside, under or into
// another, resized and maximised. The arrangement is a preference of the user, stored separately
// for a narrow picture.
import { useDebouncedCallback } from '@mantine/hooks';
import type { DockviewApi, DockviewReadyEvent } from 'dockview-react';
import { useRef, useState } from 'react';
import { preference, setPreference } from '@/shared/api/preferences';
import { newId } from '@/shared/lib/ids';
import { viewTitleOf, type Content } from './content';

// The number of views of a preset
export type Preset = '1' | '2' | '4';

// How long an arrangement must stand before it is stored, in ms, because a drag changes it many
// times
const SETTLED_MS = 500;

export interface Dock {
  // The name of the preference that stores the arrangement
  layoutKey: string;
  count: number;
  onReady: (event: DockviewReadyEvent) => void;
  arrange: (preset: Preset) => void;
  add: (content: Content) => void;
  // Shows the galaxy as observed. If no view does this yet, the first view of the galaxy on the sky
  // changes to it, or a view is added.
  showObserved: () => void;
}

export function useDock({ isFlat, isNarrow }: { isFlat: boolean; isNarrow: boolean }): Dock {
  const dock = useRef<DockviewApi | null>(null);
  const [count, setCount] = useState(0);
  const layoutKey = isNarrow ? 'galaxy-views-narrow' : 'galaxy-views';
  // A change that is not stored yet when the user leaves the screen is stored then. Later the dock
  // is gone, and it would give an arrangement without its views.
  const keepSettled = useDebouncedCallback(keepLayout, { delay: SETTLED_MS, flushOnUnmount: true });
  const arrange = (preset: Preset) => {
    if (dock.current) arrangeAs(dock.current, contentsOf(preset, isFlat), isNarrow);
  };

  const onReady = ({ api }: DockviewReadyEvent) => {
    dock.current = api;
    restore(api, layoutKey);
    if (api.panels.length === 0) arrange('4');
    setCount(api.panels.length);
    api.onDidLayoutChange(() => {
      setCount(api.panels.length);
      keepSettled(api, layoutKey);
    });
  };

  const add = (content: Content) => {
    const last = dock.current?.panels.at(-1);
    if (dock.current)
      addView(dock.current, content, last && { of: last.id, side: isNarrow ? 'below' : 'right' });
  };

  const showObserved = () => {
    const views = (dock.current?.panels ?? []).map(({ api, params }) => ({
      api,
      content: params?.view as Content,
    }));
    if (views.some(({ content }) => content.kind === 'seen')) return;
    const sky = views.find(
      ({ content }) => content.kind === 'map' && content.orientation === 'sky',
    );
    if (sky) sky.api.updateParameters({ view: { kind: 'seen' } });
    else add({ kind: 'seen' });
  };

  return { layoutKey, count, onReady, arrange, add, showObserved };
}

export function keepLayout(api: DockviewApi, layoutKey: string) {
  setPreference(layoutKey, api.toJSON());
}

const isLayout = (value: unknown): value is object => typeof value === 'object' && value !== null;

// Restores the stored arrangement. If it cannot be read, e.g. because an older Dockview wrote it,
// the dock stays empty.
function restore(api: DockviewApi, layoutKey: string) {
  const kept = preference<object | null>(layoutKey, isLayout, null);
  try {
    if (kept) api.fromJSON(kept as Parameters<DockviewApi['fromJSON']>[0]);
  } catch {
    api.clear();
  }
}

// The contents of a preset. A flat galaxy would be a line edge-on, so it gets a position-velocity
// diagram instead.
function contentsOf(preset: Preset, isFlat: boolean): Content[] {
  const contents: Content[] = [
    { kind: 'seen' },
    { kind: 'profiles', quantity: 'speed' },
    isFlat
      ? { kind: 'pv', axis: 'major' }
      : { kind: 'map', orientation: 'edge-on', quantity: 'light' },
    { kind: 'slices' },
  ];
  return contents.slice(0, Number(preset));
}

// Replaces the views by new ones: one under the other in a narrow picture, otherwise in rows of two
function arrangeAs(api: DockviewApi, contents: Content[], isNarrow: boolean) {
  api.clear();
  const ids: string[] = [];
  contents.forEach((content, i) => {
    const place: Place | undefined = isNarrow
      ? { of: ids[i - 1], side: 'below' }
      : i === 1
        ? { of: ids[0], side: 'right' }
        : { of: ids[i - 2], side: 'below' };
    ids.push(addView(api, content, i === 0 ? undefined : place));
  });
}

// The position of a new view: beside or below another one, given by its id
interface Place {
  of: string;
  side: 'right' | 'below';
}

function addView(api: DockviewApi, content: Content, place: Place | undefined): string {
  const id = newId();
  api.addPanel({
    id,
    component: 'view',
    params: { view: content },
    title: viewTitleOf(content),
    ...(place && { position: { referencePanel: place.of, direction: place.side } }),
  });
  return id;
}
