// The edits of the parameters of a new run: their properties as the layers
// of its recipe give them, and what changes one. An edit goes to the fit's
// own layer (in its names: a property replaced whole): what a galaxy gives
// is changed on its own screen.
import { useMemo, useRef } from 'react';
import { asParam, type SetupParam } from '@/entities/fit/groups';
import { itemsOf } from '@/entities/fit/recipe/items';
import { currentProperties, ownProperties, withOwnProperty } from '@/entities/fit/recipe/layers';
import { withFreedom } from '@/entities/parameter/elements';
import { settingOf, withValues, type Setting } from '@/entities/parameter/setting';
import { tiedValues } from '@/entities/parameter/ties';
import type { EditedPiece } from '@/features/drafts/useEditedPiece';
import type { Options } from '@/shared/lib/options';

interface ParamEdits {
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

export function useParamEdits(
  setup: Options,
  draft: EditedPiece,
  params: SetupParam[],
): ParamEdits {
  const own = ownProperties(setup);
  // (those just edited as they are, before the library has described the
  // fit)
  const properties = useMemo(() => currentProperties(setup, params), [params, setup]);
  const settings = useMemo(
    () => new Map(params.map((p) => [p.name, settingOf(properties, asParam(p))])),
    [params, properties],
  );
  const set = (param: SetupParam, property: unknown) =>
    draft.edit((s) => withOwnProperty(s, param.name, property));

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
      const [p, setting, property] = [
        asParam(param),
        settings.get(param.name)!,
        properties[param.name],
      ];
      if (setting.kind !== 'fixed' && setting.kind !== 'free') return;
      if (!free) fixed.current.set(param.name, property);
      const before = setting.kind === 'fixed' ? fixed.current.get(param.name) : undefined;
      set(
        param,
        before === undefined
          ? withFreedom(property, p, free)
          : withValues(before, p, setting.values),
      );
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
        if (values.length || !(param.name in own))
          set(
            param,
            withValues(undefined, asParam(param), values.length ? values : [param.default ?? 0]),
          );
        else set(param, undefined);
      }
    },
    setSolved: (param, solved) => {
      scales.current[solved ? 'own' : 'solved'].set(param.name, properties[param.name]);
      set(
        param,
        scales.current[solved ? 'solved' : 'own'].get(param.name) ??
          (solved ? { solve: param.solve } : (param.default ?? 0)),
      );
    },
  };
}

// The galaxies and the lenses of a fit that are pieces of the project, by
// their names (each once)
export function piecesOfSetup(setup: Options): string[] {
  return [...new Set(placed(setup).flatMap(({ piece }) => piece ?? []))];
}

// The piece of the galaxy (or lens) that a parameter is of (null: of none)
export function pieceOfParam(
  setup: Options,
  { owner: [section, index] }: SetupParam,
): string | null {
  if (section !== 'galaxies' && section !== 'lenses') return null;
  return itemsOf(setup, section)[Number(index)]?.piece ?? null;
}

const placed = (setup: Options) => [...itemsOf(setup, 'galaxies'), ...itemsOf(setup, 'lenses')];

// The name of a parameter in the values of its piece: without that of its
// item in the fit
export function nameInPiece({ item, name }: SetupParam): string {
  return item ? name.slice(item.length + 1) : name;
}
