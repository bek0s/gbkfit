// The colour bar of a map, under it: its ramp, from the low end of its
// range at the left to the high end at the right, round values under it
// and its unit at its end. Its ramp is as stretched on the map (see
// Stretch). A click on it opens a menu that resets the stretch, and, of a
// sequential ramp, chooses the colour map of all the maps (each with its
// swatch), and inverts it (see useColourMap).
import { useElementSize } from '@mantine/hooks';
import type { CSSProperties, ReactNode } from 'react';
import {
  COLOUR_MAPS,
  isStretched,
  mapGradient,
  rampGradient,
  setColourMap,
  signedLog,
  UNSTRETCHED,
  useColourMap,
  useScheme,
  type Stretch,
} from '@/shared/design/colours';
import { tickText, ticks } from '@/shared/lib/format';
import { DropMenu, type MenuEntry } from '@/shared/ui/overlay/overlays';

// How the colours run over the range of a map: evenly with its values, or
// (of a light, whose faint parts matter) with their square root or
// logarithm; or of values of both signs, with the logarithm of their size
// (see signedLog)
export type Scale = 'linear' | 'sqrt' | 'log' | 'signedLog';

const ON: Record<Scale, (value: number) => number> = {
  linear: (value) => value,
  sqrt: (value) => Math.sqrt(Math.max(0, value)),
  log: Math.log10,
  signedLog,
};

// The room of a value under the bar (px)
const ROOM = 64;

// The round values under a bar (of a logarithm, the powers of ten)
function marksOf([low, high]: [number, number], scale: Scale, most: number): number[] {
  if (scale === 'signedLog')
    return [
      ...marksOf([10, -low], 'log', most).map((value) => -value),
      1,
      ...marksOf([10, high], 'log', most),
    ];
  if (scale !== 'log') return ticks(low, high, most);
  const first = Math.ceil(Math.log10(low) - 1e-9);
  return Array.from(
    { length: Math.floor(Math.log10(high) + 1e-9) - first + 1 },
    (_, i) => 10 ** (first + i),
  );
}

// (about the width of a digit of a value, in px)
const DIGIT = 7;

// Where the text of a value is (x along a bar of a width, in px): centred on
// it, but within the bar, clear of the values of a bar beside it
function placeOf(x: number, text: string, width: number): CSSProperties {
  const half = (text.length * DIGIT) / 2;
  if (x < half) return { left: 0, transform: 'none' };
  if (x > width - half) return { right: 0, transform: 'none' };
  return { left: x };
}

export function ColourBar({
  range,
  scale = 'linear',
  diverging,
  unit,
  stretch = UNSTRETCHED,
  onReset,
}: {
  // (null: not known yet, a bar without values)
  range: [number, number] | null;
  scale?: Scale;
  diverging: boolean;
  // (a text, or a menu of the units it can be in)
  unit: ReactNode;
  stretch?: Stretch;
  onReset?: () => void;
}) {
  // (in the colours of the theme and scheme of the page, and the colour map
  // chosen, as they change)
  useScheme();
  const chosen = useColourMap();
  const { ref, width } = useElementSize();
  const on = ON[scale];
  const at = (value: number, [low, high]: [number, number]) =>
    (on(value) - on(low)) / (on(high) - on(low) || 1);
  const background = rampGradient(diverging, 'to right', stretch);
  const entries: MenuEntry[] = [
    ...(onReset && isStretched(stretch) ? [{ label: 'Reset stretch', onClick: onReset }] : []),
    ...(diverging
      ? []
      : [
          { section: 'Colour map' },
          ...COLOUR_MAPS.map(({ name, label }) => ({
            label,
            current: chosen.map === name,
            picture: (
              <span
                className="colour-swatch"
                style={{ background: mapGradient({ ...chosen, map: name }) }}
              />
            ),
            onClick: () => setColourMap({ ...chosen, map: name }),
          })),
          { section: 'Order' },
          {
            label: 'Inverted',
            current: chosen.inverted,
            onClick: () => setColourMap({ ...chosen, inverted: !chosen.inverted }),
          },
        ]),
  ];
  return (
    <div className="colour-bar">
      <div className="colour-scale" ref={ref}>
        {entries.length === 0 ? (
          <i
            style={{ background }}
            title="Two colours about the middle (a value such as 0): the same whatever the colour map"
          />
        ) : (
          <DropMenu
            label="Colours"
            entries={entries}
            target={
              <button
                type="button"
                className="colour-ramp"
                style={{ background }}
                title={diverging ? 'Reset the stretch' : 'Choose the colour map'}
                aria-label="Colours"
              />
            }
          />
        )}
        {range &&
          marksOf(range, scale, Math.max(2, Math.floor(width / ROOM))).map((value, _, all) => {
            const text = scale === 'signedLog' && value === 1 ? '±1' : tickText(value, all);
            return (
              <span key={value} style={placeOf(at(value, range) * width, text, width)}>
                {text}
              </span>
            );
          })}
      </div>
      {unit && <span className="colour-unit">{unit}</span>}
    </div>
  );
}
