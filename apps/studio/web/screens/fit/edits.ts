// The edits of the parameters of a new run: their properties as the layers
// of its recipe give them and as they were just edited, and what changes
// one. An edit goes to the fit's own layer (in its names: a property
// replaced whole), or, as chosen, to the values of its galaxy (or lens),
// kept with its piece by the Studio's convention (params/<piece>, in its own
// names; made if it is not there, its layer then laid out in the fit), for
// every fit that uses it: the fit's own value of it goes, as it would hide
// it.
import { useEffect, useMemo, useRef, useState } from 'react';
import { useCreateBlock, useReadBlocks, useUpdateBlock } from '../../api/queries';
import { settingOf, tiedValues, valueAt, withFreedom, withValues, type Setting } from '../../components/params';
import { isObject } from '../../components/schema';
import type { EditedBlock } from '../editing';
import { asParam } from './groups';
import type { SetupParam } from './Recipe';
import { currentProperties, itemsOf, ownProperties, pieceProperty, withItems, withOwnProperty, type Options } from './recipe';

// Where an edit goes: to the fit, or to the values of its galaxy
export type EditsTo = 'fit' | 'pieces';

export interface ParamEdits {
  // (of every parameter, by its name; the settings those of the properties)
  properties: Options;
  settings: Map<string, Setting>;
  // (why the last edit of the values of a galaxy was not written)
  error: string | null;
  // Whether the edits of a parameter are written at once, in the values of
  // its galaxy
  isWritten: (param: SetupParam) => boolean;
  // A parameter given another property (undefined: that of the layers
  // before the fit's own)
  set: (param: SetupParam, property: unknown) => void;
  // (as a slider is dragged: written in the values of a galaxy once it is
  // let go, moved)
  move: (param: SetupParam, property: unknown) => void;
  moved: (param: SetupParam) => void;
  setFree: (param: SetupParam, free: boolean) => void;
  // (null: to none; then with the property that it had, else at the value
  // of what it was tied to, if it has one here)
  setTie: (param: SetupParam, expression: string | null) => void;
  // A flux scale solved from the data, or given its own values
  setSolved: (param: SetupParam, solved: boolean) => void;
}

// (isDescribed: whether the parameters are those of the setup as it is, its
// pieces too)
export function useParamEdits({
  project,
  setup,
  draft,
  params,
  isDescribed,
  to,
}: {
  project: string;
  setup: Options;
  draft: EditedBlock;
  params: SetupParam[];
  isDescribed: boolean;
  to: EditsTo;
}): ParamEdits {
  const read = useReadBlocks(project);
  const update = useUpdateBlock();
  const create = useCreateBlock(project);
  const [error, setError] = useState<string | null>(null);
  const own = ownProperties(setup);

  // (a property on its way to the values of a galaxy, by its name, until
  // the fit is described with it: written, and none after it on its way)
  const [sent, setSent] = useState<Record<string, unknown>>({});
  const underWay = useRef(0);
  useEffect(() => {
    if (isDescribed && underWay.current === 0) setSent((all) => (Object.keys(all).length ? {} : all));
  }, [params, isDescribed]);
  // (those just edited as they are, before the library has described the
  // fit)
  const properties = useMemo(() => ({ ...currentProperties(setup, params), ...sent }), [params, setup, sent]);
  const settings = useMemo(() => new Map(params.map((p) => [p.name, settingOf(properties, asParam(p))])), [params, properties]);

  // (the piece whose values the edits of a parameter go to; null: the fit)
  const pieceToEdit = (param: SetupParam) => (to === 'pieces' ? pieceOf(setup, param) : null);
  // (the edits of the values of galaxies, one after the other: each is of
  // the file as the one before left it)
  const writes = useRef(Promise.resolve());
  const write = async (piece: string, param: SetupParam, property: unknown) => {
    // (in the values as they are now, which may have changed elsewhere)
    const [{ path: file, content }] = await read([{ folder: 'params', name: piece }]);
    const exists = content !== undefined;
    const next = { ...(isObject(content?.properties) ? content.properties : {}), [nameInPiece(param)]: property };
    if (exists) await update.mutateAsync({ path: file, content: { ...content, properties: next } });
    else await create.mutateAsync({ folder: 'params', name: piece, content: { properties: next } });
    // (its layer laid out, if the fit lacks it)
    draft.edit((s) => {
      const cleared = withOwnProperty(s, param.name, undefined);
      return withItems(cleared, 'galaxies', itemsOf(cleared, 'galaxies'), new Set([piece]));
    });
  };
  const set = (param: SetupParam, property: unknown) => {
    const piece = pieceToEdit(param);
    // (a tie to a parameter of another galaxy: of the fit alone)
    const inPiece = pieceProperty(property, param.item, params);
    if (piece === null || property === undefined || inPiece === null) {
      draft.edit((s) => withOwnProperty(s, param.name, property));
      return;
    }
    setSent((all) => ({ ...all, [param.name]: property }));
    setError(null);
    underWay.current += 1;
    writes.current = writes.current
      .then(() => write(piece, param, inPiece))
      .catch((failed: unknown) => {
        setError(failed instanceof Error ? failed.message : String(failed));
        setSent({});
      })
      .finally(() => (underWay.current -= 1));
  };

  // (what a parameter was as it was fixed here, for its limits as it is
  // freed again; the property it had as it was tied here, where the edits
  // went: none, that of its galaxy; and those that a flux scale had here
  // solved and not)
  const fixed = useRef(new Map<string, unknown>());
  const untied = useRef(new Map<string, unknown>());
  const scales = useRef({ solved: new Map<string, unknown>(), own: new Map<string, unknown>() });
  return {
    properties,
    settings,
    error,
    isWritten: (param) => pieceToEdit(param) !== null,
    set,
    move: (param, property) => {
      if (pieceToEdit(param) === null) set(param, property);
      else setSent((all) => ({ ...all, [param.name]: property }));
    },
    moved: (param) => {
      if (pieceToEdit(param) !== null && param.name in sent) set(param, sent[param.name]);
    },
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
        if (setting.kind !== 'tied') untied.current.set(param.name, pieceToEdit(param) === null ? own[param.name] : properties[param.name]);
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
