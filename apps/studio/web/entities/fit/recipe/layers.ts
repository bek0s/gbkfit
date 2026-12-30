// The values of the parameters of a fit. The section params is a list of layers, and a later layer
// replaces the values of the earlier ones.
//
// The first layers have the values of the galaxies and lenses that are pieces. The Studio saves
// these values in params/<piece>, with the names that the parameters have in the piece. The layer
// is <piece> for a single galaxy without a name, and {of: <name>, use: <piece>} otherwise. Then
// come the layers that the user has written, which are not changed. The last layer that is written
// in the fit is the fit's own layer. It uses the names of the fit, and the screen writes its edits
// there.
import { keyName } from '@/entities/parameter/param';
import { isObject, type Options } from '@/shared/lib/options';
import { itemsOf } from './items';

function layersOf(setup: Options): unknown[] {
  const params = setup.params;
  return Array.isArray(params) ? params : params === undefined || params === null ? [] : [params];
}

// The setup with other layers. In a fit written by hand, params can be the fit's own layer itself
// and not a list. This stays so as long as there is no other layer.
function withLayers(setup: Options, layers: unknown[]): Options {
  const isOne = isObject(setup.params) && layers.length === 1 && isOwn(layers[0]);
  return { ...setup, params: isOne ? layers[0] : layers };
}

// ---------------------------------------------------------------------------
// The layers of its galaxies and lenses

// A galaxy or a lens that is a piece, with the layer for its values. `key` is the layer as a text,
// to find it among the layers of a setup.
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

// The pieces whose values the setup uses. A fit written by hand can leave out the layer of a piece
// and give all values itself.
export function layeredPieces(setup: Options): Set<string> {
  const keys = keysOf(setup);
  return new Set(
    pieceLayers(setup).flatMap(({ piece, key }) => (keys.includes(key) ? [piece] : [])),
  );
}

// Whether the piece of a galaxy or lens gives values for its parameters, and whether the fit's own
// layer does. `piece` is null if the item is written in the setup, and `parameters` are the names
// of its parameters.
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

// The setup with new layers for the values of its galaxies and lenses, before all other layers.
// `before` is the setup before the change, and its old layers are removed. A piece without saved
// values gets a layer too, so that the fit uses its values once they are saved. The exception is a
// piece that had no layer before.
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

// Whether a layer is written in the setup and has the names of the fit
function isOwn(layer: unknown): layer is Options {
  return isObject(layer) && !('of' in layer) && !('use' in layer);
}

export function ownProperties(setup: Options): Options {
  const own = layersOf(setup).findLast(isOwn);
  return isObject(own?.properties) ? own.properties : {};
}

// The setup with a property in the fit's own layer. With undefined the property is removed, and the
// value of an earlier layer counts again.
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

// The properties of the parameters, from their descriptions and from the setup as it is now,
// because the descriptions can be of an older state of the setup. The fit's own layer is only used
// if it is the last layer, because otherwise a later layer can replace its values.
export function currentProperties(setup: Options, params: { properties: Options }[]): Options {
  const last = isOwn(layersOf(setup).at(-1)) ? ownProperties(setup) : {};
  return Object.assign({}, ...params.map((p) => p.properties), last) as Options;
}

// The keys in the fit's own layer that belong to no parameter, e.g. of a component that was removed
// from its galaxy. There are none if the parameters are not known, because the library could not
// describe the setup.
export function leftoverKeys(setup: Options, params: { name: string }[]): string[] {
  if (params.length === 0) return [];
  const names = new Set(params.map((p) => p.name));
  return Object.keys(ownProperties(setup)).filter((key) => !names.has(keyName(key)));
}

// The label of the source of a property, from the file that the server names: this fit, or the
// piece with the values; null if there is no source
export function layerSource(
  layer: string | null | undefined,
  setupFile: string,
): { label: string; own: boolean } | null {
  if (!layer) return null;
  if (layer === setupFile) return { label: 'this fit', own: true };
  const match = /^params\/(.+)\.(yaml|json)$/.exec(layer);
  return { label: match ? match[1] : layer, own: false };
}
