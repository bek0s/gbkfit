import { useProjectPath } from '@/entities/location/pageLocation';
import { ofWorkspace } from '@/shared/api/workspace';
import { useRemembered } from '@/shared/lib/remember';

export type OpenParts = ReturnType<typeof useOpenParts>;

// The parts of a model that are unfolded in its sheet, by their keys, in the order they were
// unfolded. Until the user folds or unfolds one, only the first part is unfolded. The browser
// remembers them for each model, and they stay unfolded as parts are added, removed or renamed.
export function useOpenParts(model: 'galaxy' | 'lens', name: string, first: string | undefined) {
  const [unfolded, setUnfolded] = useRemembered<string[] | null>(
    ofWorkspace(`${model}-parts:${useProjectPath()}/${name}`),
    null,
  );
  const opened = (was: string[] | null) => was ?? (first === undefined ? [] : [first]);
  const change = (to: (keys: string[]) => string[]) => setUnfolded((was) => to(opened(was)));
  const without = (keys: string[], key: string) => keys.filter((other) => other !== key);
  const keys = opened(unfolded);
  return {
    keys,
    isOpen: (key: string) => keys.includes(key),
    toggle: (key: string) =>
      change((all) => (all.includes(key) ? without(all, key) : [...all, key])),
    setAll: (those: string[], isOpen: boolean) =>
      change((all) => [...all.filter((key) => !those.includes(key)), ...(isOpen ? those : [])]),
    show: (key: string) => change((all) => [...without(all, key), key]),
    rename: (from: string, to: string) =>
      change((all) => all.map((key) => (key === from ? to : key))),
    forget: (key: string) => change((all) => without(all, key)),
  };
}
