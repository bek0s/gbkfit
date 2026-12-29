// The values of the parameters of a fit: its section params, a list of layers, a later one
// replacing what an earlier one gives.
//
// First come the values of each galaxy and lens that is a piece. By the Studio's
// convention they are kept with it, in params/<piece> and in its own names, and their
// layer is the piece for the only galaxy without a name, else {of: <name>, use: <piece>}.
// Then come the layers that the user wrote, kept as they are. The fit's own layer is the
// last one in place: its properties are in the names of the fit, and the edits of the
// screen go there.
import { isObject, type Options } from '@/entities/library/schema';
import { keyName } from '@/entities/parameter/param';
import { itemsOf } from './items';

function layersOf(setup: Options): unknown[] {
  const params = setup.params;
  return Array.isArray(params) ? params : params === undefined || params === null ? [] : [params];
}

// The setup with other layers. A section params that is the fit's own layer and not a
// list, as of a fit written by hand, stays so while it is the only one.
function withLayers(setup: Options, layers: unknown[]): Options {
  const isOne = isObject(setup.params) && layers.length === 1 && isOwn(layers[0]);
  return { ...setup, params: isOne ? layers[0] : layers };
}

// ---------------------------------------------------------------------------
// The layers of its galaxies and lenses

// A galaxy or a lens that is a piece, with the layer of its values, and that as text to
// find it among those of a setup
interface PieceLayer {
  piece: string;
  layer: unknown;
  key: string;
}

function pieceLayers(setup: Options): PieceLayer[] {
  const items = (['galaxies', 'lenses'] as const).flatMap((section) => itemsOf(setup, section));
  return items.flatMap(({ name, piece }) => {
    if (piece === null) return [];
    const layer = name === null ? piece : { of: name, use: piece };
    return [{ piece, layer, key: JSON.stringify(layer) }];
  });
}

const keysOf = (setup: Options) => layersOf(setup).map((layer) => JSON.stringify(layer));

// The pieces of a setup whose values it takes. A fit written by hand can leave out the
// layer of one, and give all its values itself.
export function layeredPieces(setup: Options): Set<string> {
  const keys = keysOf(setup);
  return new Set(
    pieceLayers(setup).flatMap(({ piece, key }) => (keys.includes(key) ? [piece] : [])),
  );
}

// Whether a galaxy or a lens gives its parameters values (piece: its piece, if it is one),
// and whether the fit's own layer does, given their names
export function giversOf(
  setup: Options,
  piece: string | null,
  parameters: string[],
  valued: Set<string>,
): { ofPiece: boolean; ofFit: boolean } {
  return {
    ofPiece: piece !== null && valued.has(piece) && layeredPieces(setup).has(piece),
    ofFit: Object.keys(ownProperties(setup)).some((key) => parameters.includes(keyName(key))),
  };
}

// The setup with the layers of its galaxies and lenses laid out anew, first of all, given
// the setup before these changed, whose layers of them go. A piece without saved values,
// which is not among the valued, has its layer too, for the fit to have them once they
// are saved; but not where the setup was without it before.
export function withPieceLayers(setup: Options, before: Options, valued: Set<string>): Options {
  const keys = keysOf(before);
  const old = pieceLayers(before);
  const without = old
    .filter(({ piece, key }) => !valued.has(piece) && !keys.includes(key))
    .map(({ piece }) => piece);
  const laid = pieceLayers(setup)
    .filter(({ piece }) => !without.includes(piece))
    .map(({ layer }) => layer);
  const kept = layersOf(before).filter((_, i) => !old.some(({ key }) => key === keys[i]));
  return withLayers(setup, [...laid, ...kept]);
}

// ---------------------------------------------------------------------------
// The fit's own layer

// Whether a layer is in place and of no item
function isOwn(layer: unknown): layer is Options {
  return isObject(layer) && !('of' in layer) && !('use' in layer);
}

export function ownProperties(setup: Options): Options {
  const own = layersOf(setup).findLast(isOwn);
  return isObject(own?.properties) ? own.properties : {};
}

// The setup with a property of the fit's own layer. Undefined takes it out, and the value
// of the layers before it shows again.
export function withOwnProperty(setup: Options, key: string, property: unknown): Options {
  const layers = [...layersOf(setup)];
  let at = layers.findLastIndex(isOwn);
  if (at < 0) {
    if (property === undefined) return setup;
    layers.push({ properties: {} });
    at = layers.length - 1;
  }
  const own = layers[at] as Options;
  const properties = { ...(isObject(own.properties) ? own.properties : {}) };
  if (property === undefined) delete properties[key];
  else properties[key] = property;
  layers[at] = { ...own, properties };
  return withLayers(setup, layers);
}

// The properties of the parameters described of a setup, with those of the setup itself
// as they are now: a description may be of the setup a moment ago. The fit's own hold
// whatever the other layers give only where its layer is the last.
export function currentProperties(setup: Options, params: { properties: Options }[]): Options {
  const last = isOwn(layersOf(setup).at(-1)) ? ownProperties(setup) : {};
  return Object.assign({}, ...params.map((p) => p.properties), last) as Options;
}

// The keys of the fit's own layer that are of none of its parameters, as of a component
// since taken out of a galaxy. Without any parameters there are none: the library could
// not tell them.
export function leftoverKeys(setup: Options, params: { name: string }[]): string[] {
  if (params.length === 0) return [];
  const names = new Set(params.map((p) => p.name));
  return Object.keys(ownProperties(setup)).filter((key) => !names.has(keyName(key)));
}

// What gives a parameter its properties, for people, from the file that the server names:
// the fit itself, the values of a piece, or null for nothing
export function sourceOf(
  layer: string | null | undefined,
  setupFile: string,
): { label: string; own: boolean } | null {
  if (!layer) return null;
  if (layer === setupFile) return { label: 'this fit', own: true };
  const match = /^params\/(.+)\.(yaml|json)$/.exec(layer);
  return { label: match ? match[1] : layer, own: false };
}
