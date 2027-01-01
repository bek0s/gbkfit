// The edits of the parameters of a new run. The properties of a parameter come from the layers of
// the recipe. An edit changes only the layer of the fit itself, where it replaces the whole
// property under the name of the parameter in the fit. What a galaxy gives is changed on the screen
// of the galaxy.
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
  // The property and the setting of every parameter, by its name
  properties: Options;
  settings: Map<string, Setting>;
  // Gives a parameter another property. If it is undefined, the parameter goes back to that of the
  // layers before the fit.
  set: (param: SetupParam, property: unknown) => void;
  setFree: (param: SetupParam, free: boolean) => void;
  // Ties a parameter to an expression, or unties it if the expression is null. A parameter that was
  // tied here gets back the property that it had. Otherwise it gets the value of the expression, if
  // that is known here.
  setTie: (param: SetupParam, expression: string | null) => void;
  // Has a parameter solved from the data, or gives it back the property that it had here before. If
  // it had none, it gets that of its piece, or else its default.
  setSolved: (param: SetupParam, solved: boolean, ofPiece: unknown) => void;
}

export function useParamEdits(
  setup: Options,
  draft: EditedPiece,
  params: SetupParam[],
): ParamEdits {
  const own = ownProperties(setup);
  // Edits show at once, before the library has described the fit again
  const properties = useMemo(() => currentProperties(setup, params), [params, setup]);
  const settings = useMemo(
    () => new Map(params.map((p) => [p.name, settingOf(properties, asParam(p))])),
    [params, properties],
  );
  const set = (param: SetupParam, property: unknown) =>
    draft.edit((s) => withOwnProperty(s, param.name, property));

  // What parameters had before an edit on this page, by name. `fixed` is the property of a
  // parameter before it was fixed, whose limits come back when it is freed again. `untied` is the
  // property of the fit before the parameter was tied. `solves` has the properties of the fit for a
  // parameter with and without being solved.
  const fixed = useRef(new Map<string, unknown>());
  const untied = useRef(new Map<string, unknown>());
  const solves = useRef({ solved: new Map<string, unknown>(), own: new Map<string, unknown>() });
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
    setSolved: (param, solved, ofPiece) => {
      solves.current[solved ? 'own' : 'solved'].set(param.name, own[param.name]);
      const before = solves.current[solved ? 'solved' : 'own'];
      if (before.has(param.name)) set(param, before.get(param.name));
      else if (solved) set(param, { solve: param.solve });
      else set(param, ofPiece === undefined ? (param.default ?? 0) : undefined);
    },
  };
}

// The names of the galaxies and lenses of a fit that are pieces of the project, each once
export function piecesOfSetup(setup: Options): string[] {
  return [...new Set(placed(setup).flatMap(({ piece }) => piece ?? []))];
}

// The piece of the galaxy or lens that a parameter belongs to. Null if there is none.
export function pieceOfParam(
  setup: Options,
  { owner: [section, index] }: SetupParam,
): string | null {
  if (section !== 'galaxies' && section !== 'lenses') return null;
  return itemsOf(setup, section)[Number(index)]?.piece ?? null;
}

const placed = (setup: Options) => [...itemsOf(setup, 'galaxies'), ...itemsOf(setup, 'lenses')];

// The name of a parameter in the values of its piece. It lacks the name that the piece has in the
// fit.
export function nameInPiece({ item, name }: SetupParam): string {
  return item ? name.slice(item.length + 1) : name;
}
