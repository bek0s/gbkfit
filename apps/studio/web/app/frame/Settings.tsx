// The settings of the user, in a dialog that the rail and Go to open; by
// section, chosen at its left:
//  - Appearance: the colour scheme (that of the system, light or dark;
//    see theme.ts), and the theme, each shown by a sample of the Studio in
//    its colours, in the scheme in use;
//  - Layout: the side of the options of a screen;
//  - Maps: the colour map of the maps of values (also chosen from the
//    colour bar of a map), and whether it is inverted;
//  - Hardware: where the pictures of models are rendered.
// They are preferences of the user (see api/preferences.ts), kept by the
// server in the folder of the user, which the dialog names (or why they
// could not be kept, e.g. a file edited by hand that is no longer valid
// JSON). The mark of
// the tab of the browser is in the accent of the theme.
import {
  useComputedColorScheme,
  useMantineColorScheme,
  type MantineColorScheme,
} from '@mantine/core';
import { useEffect, useState, type CSSProperties, type ReactNode } from 'react';
import { deviceName, deviceOf, isDriver, memoryText } from '@/entities/library/devices';
import type { Options } from '@/entities/library/schema';
import { setPreference, usePreference, usePreferencesStatus } from '@/shared/api/preferences';
import { useDevices } from '@/shared/api/queries';
import {
  COLOUR_MAPS,
  setColourMap,
  useColourMap,
  type ColourChoice,
} from '@/shared/design/colours';
import { colourMaps, STEPS, THEMES, type Scheme } from '@/shared/design/palette';
import { setTheme, useTheme } from '@/shared/design/theme';
import { NavItem } from '@/shared/ui/button/buttons';
import { ChoiceBox } from '@/shared/ui/field/fields';
import { Check, Segments } from '@/shared/ui/field/inputs';
import { CheckIcon } from '@/shared/ui/icons/icons';
import { Dialog } from '@/shared/ui/overlay/overlays';
import { setSheetSide, useSheetSide, type SheetSide } from '@/shared/ui/sheet/sheet';

const SECTIONS = ['Appearance', 'Layout', 'Maps', 'Hardware'] as const;
type Section = (typeof SECTIONS)[number];

// (the mark of the tab, in the accent of the theme)
export function useTabMark(): void {
  const theme = useTheme();
  const inUse = useComputedColorScheme('dark');
  useEffect(() => markTab(theme[inUse].accent), [theme, inUse]);
}

export function SettingsDialog({ onClose }: { onClose: () => void }) {
  const [section, setSection] = useState<Section>('Appearance');
  const { file, problem } = usePreferencesStatus();
  return (
    <Dialog title="Settings" onClose={onClose} wide>
      <div className="settings">
        <nav className="settings-nav" aria-label="Sections">
          {SECTIONS.map((each) => (
            <NavItem
              key={each}
              label={each}
              active={each === section}
              onClick={() => setSection(each)}
            />
          ))}
        </nav>
        <div className="settings-page">
          {section === 'Appearance' ? (
            <Appearance />
          ) : section === 'Layout' ? (
            <Layout />
          ) : section === 'Maps' ? (
            <Maps />
          ) : (
            <Hardware />
          )}
        </div>
      </div>
      {problem ? (
        <p className="settings-file" data-problem>
          Not saved: {problem}
        </p>
      ) : (
        file && (
          <p className="settings-file">
            Kept in <code>{file}</code>
          </p>
        )
      )}
    </Dialog>
  );
}

// (a setting: its name, what it is, and its control)
function Setting({ name, help, children }: { name: string; help?: string; children: ReactNode }) {
  return (
    <section className="setting">
      <h3>{name}</h3>
      {help && <p>{help}</p>}
      {children}
    </section>
  );
}

function Appearance() {
  const { colorScheme, setColorScheme } = useMantineColorScheme();
  const inUse = useComputedColorScheme('dark');
  const theme = useTheme();
  return (
    <>
      <Setting name="Light or dark">
        <Segments<MantineColorScheme>
          label="Light or dark"
          value={colorScheme}
          onChange={setColorScheme}
          items={[
            { value: 'auto', label: 'System' },
            { value: 'light', label: 'Light' },
            { value: 'dark', label: 'Dark' },
          ]}
        />
      </Setting>
      <Setting name="Theme">
        <div className="theme-choices" role="radiogroup" aria-label="Theme">
          {THEMES.map((each) => (
            <button
              key={each.id}
              type="button"
              role="radio"
              aria-checked={each.id === theme.id}
              className="theme-choice"
              onClick={() => setTheme(each.id)}
            >
              <ThemeSample scheme={each[inUse]} />
              <span className="theme-choice-name">
                {each.label}
                {each.id === theme.id && <CheckIcon />}
              </span>
            </button>
          ))}
        </div>
      </Setting>
    </>
  );
}

function Layout() {
  const side = useSheetSide();
  return (
    <Setting name="Options of a screen">
      <Segments<SheetSide>
        label="The side of the options of a screen"
        value={side}
        onChange={setSheetSide}
        items={[
          { value: 'left', label: 'Left' },
          { value: 'right', label: 'Right' },
        ]}
      />
    </Setting>
  );
}

function Maps() {
  const chosen = useColourMap();
  const theme = useTheme();
  const inUse = useComputedColorScheme('dark');
  return (
    <>
      <Setting name="Colour map" help="Except velocities and residuals">
        <div className="map-choices" role="radiogroup" aria-label="Colour map">
          {COLOUR_MAPS.map(({ name, label }) => (
            <button
              key={name}
              type="button"
              role="radio"
              aria-checked={name === chosen.map}
              className="map-choice"
              onClick={() => setColourMap({ ...chosen, map: name })}
            >
              <span
                className="map-choice-ramp"
                style={{ background: gradient({ ...chosen, map: name }, theme[inUse]) }}
              />
              <span>{label}</span>
              {name === chosen.map && <CheckIcon />}
            </button>
          ))}
        </div>
        <Check
          label="Inverted"
          checked={chosen.inverted}
          onChange={(inverted) => setColourMap({ ...chosen, inverted })}
        />
      </Setting>
    </>
  );
}

// (without a choice, the first card renders them, if there is one; the
// processor, if the card chosen is gone: as the server does)
function Hardware() {
  const devices = useDevices().data ?? [];
  const driver = usePreference<Options | null>('pictures', isDriver, null);
  const chosen = driver ? (deviceOf(devices, driver) ?? devices[0]) : (devices[1] ?? devices[0]);
  return (
    <Setting name="Previews" help="A fit has its own, beside Run">
      <ChoiceBox
        label="What renders the previews"
        text={chosen ? deviceName(chosen, devices) : ''}
        entries={devices.map((device) => ({
          label: deviceName(device, devices),
          description: memoryText(device),
          current: device === chosen,
          onClick: () => setPreference('pictures', device.driver),
        }))}
      />
    </Setting>
  );
}

// (the colours of a colour map, as chosen, from low to high: that of the
// theme from its scheme, rather than the tokens of the page, which change
// only once the page has been drawn in it)
function gradient({ map, inverted }: ColourChoice, scheme: Scheme): string {
  const colours =
    map in colourMaps
      ? [...colourMaps[map].colours]
      : Array.from({ length: STEPS }, (_, i) => scheme[`seq${i}` as keyof Scheme]);
  if (inverted) colours.reverse();
  return `linear-gradient(to right, ${colours.join(', ')})`;
}

// (a theme in a scheme, as a small Studio: its bar, a panel with the rows
// of a list, one chosen, a map of a galaxy in the colours of its map, and
// a button of its accent)
function ThemeSample({ scheme }: { scheme: Scheme }) {
  const at = (fraction: number) =>
    scheme[`seq${Math.round(fraction * (STEPS - 1))}` as keyof Scheme];
  const colours = {
    '--sample-bg': scheme.bg,
    '--sample-panel': scheme.panel,
    '--sample-line': scheme.line,
    '--sample-fg': scheme.fg2,
    '--sample-muted': scheme.muted,
    '--sample-sel': scheme.sel,
    '--sample-accent-text': scheme['accent-text'],
    '--sample-accent': scheme.accent,
    '--sample-fill': scheme['accent-fill'],
    '--sample-on-fill': scheme['on-accent'],
    '--sample-map': `radial-gradient(ellipse 46% 24% at 50% 50%, ${at(1)}, ${at(0.75)} 35%, ${at(0.45)} 70%, ${at(0)})`,
    '--sample-sky': at(0),
  } as CSSProperties;
  return (
    <span className="theme-sample" style={colours} aria-hidden>
      <i className="theme-sample-bar" />
      <i className="theme-sample-list">
        <b />
        <b data-chosen />
        <b />
        <b />
      </i>
      <i className="theme-sample-stage">
        <i className="theme-sample-map" />
        <i className="theme-sample-button" />
      </i>
    </span>
  );
}

// (the mark of the tab: the mark of the logo, see icons.tsx, in a colour)
function markTab(colour: string) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${colour}" stroke-width="1.8"><ellipse cx="12" cy="12" rx="10" ry="4.5" transform="rotate(-30 12 12)"/><circle cx="12" cy="12" r="2.2"/></svg>`;
  const link = document.querySelector<HTMLLinkElement>('link[rel="icon"]');
  if (link) link.href = `data:image/svg+xml,${encodeURIComponent(svg)}`;
}
