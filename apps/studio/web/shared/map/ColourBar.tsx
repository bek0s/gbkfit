// The colour bar under a map. The bar shows the colours from the low end of the range at the left
// to the high end at the right, with round values under it and the unit at its right. The colours
// are stretched as on the map (see Stretch). A click opens a menu that resets the stretch. For a
// sequential map the menu also changes the colour map of all the maps in the Studio, and inverts it
// (see useColourMap).
import { useElementSize } from '@mantine/hooks';
import type { CSSProperties, ReactNode } from 'react';
import {
  COLOUR_MAPS,
  colourAt,
  gradientOf,
  setColourMap,
  stopsOf,
  useColourMap,
  useRamp,
} from '@/shared/design/ramp';
import { useTokens } from '@/shared/design/tokens';
import { ticks, tickText } from '@/shared/plot/ticks';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import styles from './ColourBar.module.css';
import { onScale, type Scale } from './scale';
import { isStretched, stretched, UNSTRETCHED, type Stretching } from './stretch';

// The least space between two values under the bar (px)
const ROOM = 64;

// The values that are written under a bar: round ones, or the powers of ten on a logarithmic scale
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

// The approximate width of a digit (px)
const DIGIT = 7;

// The style that puts the text of a value under its place `x` on a bar (px). The text is centred
// there, but does not reach beyond the bar, where the text of a neighbouring bar could be.
function placeOf(x: number, text: string, width: number): CSSProperties {
  const half = (text.length * DIGIT) / 2;
  if (x < half) return { left: 0, transform: 'none' };
  if (x > width - half) return { right: 0, transform: 'none' };
  return { left: x };
}

// Where the colours of a stretched bar are computed, as fractions of its length. The colours of a
// strong stretch change abruptly, so the fractions lie close together.
const FRACTIONS = Array.from({ length: 65 }, (_, k) => k / 64);

export function ColourBar({
  range,
  scale = 'linear',
  diverging = false,
  unit,
  stretch = UNSTRETCHED,
  onStretch,
}: Partial<Stretching> & {
  // null while the range is not known; the bar then has no values
  range: [number, number] | null;
  scale?: Scale;
  diverging?: boolean;
  // The text of the unit, or a menu of units
  unit: ReactNode;
}) {
  const { stops } = useRamp(diverging);
  const tokens = useTokens();
  const chosen = useColourMap();
  const { ref, width } = useElementSize();
  const on = onScale[scale];
  const at = (value: number, [low, high]: [number, number]) =>
    (on(value) - on(low)) / (on(high) - on(low) || 1);
  const background = gradientOf(
    isStretched(stretch)
      ? FRACTIONS.map((fraction) => colourAt(stops, stretched(fraction, stretch)))
      : stops,
  );
  const entries: MenuEntry[] = [
    ...(onStretch && isStretched(stretch)
      ? [{ label: 'Reset stretch', onClick: () => onStretch(UNSTRETCHED) }]
      : []),
    ...(diverging
      ? []
      : [
          { section: 'Colour map' },
          ...COLOUR_MAPS.map(({ name, label }) => ({
            label,
            current: chosen.map === name,
            picture: (
              <span
                className={styles.swatch}
                style={{ background: gradientOf(stopsOf({ ...chosen, map: name }, tokens)) }}
              />
            ),
            onClick: () => setColourMap({ map: name }),
          })),
          { section: 'Order' },
          {
            label: 'Inverted',
            current: chosen.inverted,
            onClick: () => setColourMap({ inverted: !chosen.inverted }),
          },
        ]),
  ];
  return (
    <div className={styles.bar} data-part="colour-bar">
      <div className={styles.scale} ref={ref}>
        {entries.length === 0 ? (
          <i
            className={styles.ramp}
            style={{ background }}
            title="Two colours about the middle (a value such as 0): the same whatever the colour map"
          />
        ) : (
          <Menu
            label="Colours"
            entries={entries}
            target={
              <button
                type="button"
                className={styles.ramp}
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
      {unit && <span className={styles.unit}>{unit}</span>}
    </div>
  );
}
