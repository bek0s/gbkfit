// The edits of the parameters of a new run: their properties as the layers
// of its recipe give them, and what changes one. An edit goes to the fit's
// own layer (in its names: a property replaced whole): what a galaxy gives
// is changed on its own screen.
import { useMemo, useRef } from 'react';
import { settingOf, tiedValues, valueAt, withFreedom, withValues, type Setting } from '../../components/params';
import type { EditedBlock } from '../editing';
import { asParam } from './groups';
import type { SetupParam } from './Recipe';
import { currentProperties, itemsOf, ownProperties, withOwnProperty, type Options } from './recipe';

export interface ParamEdits {
  // (of every parameter, by its name; the settings those of the properties)
  properties: Options;
  settings: Map<string, Setting>;
  // A parameter given another property (undefined: that of the layers
  // before the fit's own)
  set: (param: SetupParam, property: unknown) => void;
  setFree: (param: SetupParam, free: boolean) => void;
  // (null: to none; then with the property that it had, else at the value
  // of what it was tied to, if it has one here)
  setTie: (param: SetupParam, expression: string | null) => void;
  // A flux scale solved from the data, or given its own values
  setSolved: (param: SetupParam, solved: boolean) => void;
}

export function useParamEdits(setup: Options, draft: EditedBlock, params: SetupParam[]): ParamEdits {
  const own = ownProperties(setup);
  // (those just edited as they are, before the library has described the
  // fit)
  const properties = useMemo(() => currentProperties(setup, params), [params, setup]);
  const settings = useMemo(() => new Map(params.map((p) => [p.name, settingOf(properties, asParam(p))])), [params, properties]);
  const set = (param: SetupParam, property: unknown) => draft.edit((s) => withOwnProperty(s, param.name, property));

  // (what a parameter was as it was fixed here, for its limits as it is
  // freed again; the property of the fit's own that it had as it was tied
  // here; and those that a flux scale had here solved and not)
  const fixed = useRef(new Map<string, unknown>());
  const untied = useRef(new Map<string, unknown>());
  const scales = useRef({ solved: new Map<string, unknown>(), own: new Map<string, unknown>() });
  return {
    properties,
    settings,
    set,
    setFree: (param, free) => {
      const [p, setting, property] = [asParam(param), settings.get(param.name)!, properties[param.name]];
      if (setting.kind !== 'fixed' && setting.kind !== 'free') return;
      if (!free) fixed.current.set(param.name, property);
      const before = setting.kind === 'fixed' ? fixed.current.get(param.name) : undefined;
      set(param, before === undefined ? withFreedom(property, p, free) : withValues(before, p, setting.values));
    },
    setTie: (param, expression) => {
      const setting = settings.get(param.name)!;
      if (expression !== null) {
        if (setting.kind !== 'tied') untied.current.set(param.name, own[param.name]);
        set(param, expression);
      } else if (setting.kind !== 'tied') return;
      else if (untied.current.has(param.name)) {
        set(param, untied.current.get(param.name));
        untied.current.delete(param.name);
      } else {
        const values = tiedValues(setting.expression, properties, params.map(asParam));
        if (values.length || !(param.name in own)) set(param, withValues(undefined, asParam(param), values.length ? values : [param.default ?? 0]));
        else set(param, undefined);
      }
    },
    setSolved: (param, solved) => {
      scales.current[solved ? 'own' : 'solved'].set(param.name, properties[param.name]);
      set(param, scales.current[solved ? 'solved' : 'own'].get(param.name) ?? (solved ? { solve: param.solve } : (param.default ?? 0)));
    },
  };
}

// The setup with the best values of a run (by the elements that it fitted,
// e.g. 'disk_vt[3]') as the values of its parameters, in the fit's own
// layer, the rest of them as it is (e.g. their limits, or that one is
// fixed); one tied, solved from the data or set otherwise stays so
export function withBestOf(setup: Options, params: SetupParam[], best: Record<string, number>): Options {
  const properties = currentProperties(setup, params);
  return params.reduce((next, param) => {
    const setting = settingOf(properties, param);
    if (setting.kind !== 'fixed' && setting.kind !== 'free') return next;
    const elements = Array.from({ length: param.size }, (_, i) => best[`${param.name}[${i}]`]);
    const values = param.name in best ? [best[param.name]] : elements.map((value, i) => value ?? valueAt(setting.values, i) ?? 0);
    if (!(param.name in best) && elements.every((value) => value === undefined)) return next;
    return withOwnProperty(next, param.name, withValues(properties[param.name], asParam(param), values));
  }, setup);
}

// The galaxies and the lenses of a fit that are pieces of the project, by
// their names (each once)
export function piecesOf(setup: Options): string[] {
  return [...new Set(placed(setup).flatMap(({ piece }) => piece ?? []))];
}

// The piece of the galaxy (or lens) that a parameter is of (null: of none)
export function pieceOf(setup: Options, param: SetupParam): string | null {
  return placed(setup).find(({ name }) => (name ?? '') === param.item)?.piece ?? null;
}

const placed = (setup: Options) => [...itemsOf(setup, 'galaxies'), ...itemsOf(setup, 'lenses')];

// The name of a parameter in the values of its piece: without that of its
// item in the fit
export function nameInPiece({ item, name }: SetupParam): string {
  return item ? name.slice(item.length + 1) : name;
}
