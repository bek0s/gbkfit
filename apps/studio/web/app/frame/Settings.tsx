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
import clsx from 'clsx';
import { useEffect, useId, useState, type CSSProperties, type ReactNode } from 'react';
import { deviceName, deviceOf, isDriver, memoryText } from '@/entities/library/devices';
import { useDevices } from '@/entities/library/queries';
import type { Options } from '@/entities/library/schema';
import { setPreference, usePreference, usePreferencesStatus } from '@/shared/api/preferences';
import { COLOUR_MAPS, gradientOf, setColourMap, stopsOf, useColourMap } from '@/shared/design/ramp';
import { STEPS, THEMES, type Scheme } from '@/shared/design/palette';
import { setTheme, useTheme } from '@/shared/design/theme';
import { useTokens } from '@/shared/design/tokens';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { Segments } from '@/shared/ui/field/Segments';
import { Select } from '@/shared/ui/field/Select';
import { CheckIcon } from '@/shared/ui/icons/icons';
import { NavItem } from '@/shared/ui/list/NavItem';
import { Dialog } from '@/shared/ui/overlay/Dialog';
import { setSheetSide, type SheetSide, useSheetSide } from '@/shared/ui/sheet/sheetSide';
import styles from './Settings.module.css';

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
      <div className={styles.settings}>
        <nav className={styles.sections} aria-label="Sections">
          {SECTIONS.map((each) => (
            <NavItem
              key={each}
              label={each}
              active={each === section}
              onClick={() => setSection(each)}
            />
          ))}
        </nav>
        <div className={styles.page}>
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
        <p className={styles.file} data-problem>
          Not saved: {problem}
        </p>
      ) : (
        file && (
          <p className={styles.file}>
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
    <section className={styles.setting}>
      <h3>{name}</h3>
      {help && <p>{help}</p>}
      {children}
    </section>
  );
}

// One of a group of choices, each a sample of what it is: a radio of the browser, which has
// its keys, that is not seen itself
const Choice = ({
  of,
  className,
  isChosen,
  onChoose,
  children,
}: {
  of: string;
  className: string;
  isChosen: boolean;
  onChoose: () => void;
  children: ReactNode;
}) => (
  <label className={clsx(styles.choice, className)}>
    <input type="radio" name={of} checked={isChosen} onChange={onChoose} />
    {children}
  </label>
);

function Appearance() {
  const { colorScheme, setColorScheme } = useMantineColorScheme();
  const inUse = useComputedColorScheme('dark');
  const theme = useTheme();
  const group = useId();
  return (
    <>
      <Setting name="Light or dark">
        <Segments<MantineColorScheme>
          label="Light or dark"
          value={colorScheme}
          onChange={setColorScheme}
          options={[
            { value: 'auto', label: 'System' },
            { value: 'light', label: 'Light' },
            { value: 'dark', label: 'Dark' },
          ]}
        />
      </Setting>
      <Setting name="Theme">
        <div className={styles.themes} role="radiogroup" aria-label="Theme">
          {THEMES.map((each) => (
            <Choice
              key={each.id}
              of={group}
              className={styles.theme}
              isChosen={each.id === theme.id}
              onChoose={() => setTheme(each.id)}
            >
              <ThemeSample scheme={each[inUse]} />
              <span className={styles.themeName}>
                {each.label}
                {each.id === theme.id && <CheckIcon />}
              </span>
            </Choice>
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
        options={[
          { value: 'left', label: 'Left' },
          { value: 'right', label: 'Right' },
        ]}
      />
    </Setting>
  );
}

function Maps() {
  const chosen = useColourMap();
  const tokens = useTokens();
  const group = useId();
  return (
    <>
      <Setting name="Colour map" help="Except velocities and residuals">
        <div className={styles.maps} role="radiogroup" aria-label="Colour map">
          {COLOUR_MAPS.map(({ name, label }) => (
            <Choice
              key={name}
              of={group}
              className={styles.map}
              isChosen={name === chosen.map}
              onChoose={() => setColourMap({ map: name })}
            >
              <span
                className={styles.ramp}
                style={{ background: gradientOf(stopsOf({ ...chosen, map: name }, tokens)) }}
              />
              <span>{label}</span>
              {name === chosen.map && <CheckIcon />}
            </Choice>
          ))}
        </div>
        <Checkbox
          label="Inverted"
          checked={chosen.inverted}
          onChange={(inverted) => setColourMap({ inverted })}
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
      <Select
        label="What renders the previews"
        value={chosen ? devices.indexOf(chosen) : null}
        options={devices.map((device, i) => ({
          value: i,
          label: deviceName(device, devices),
          description: memoryText(device),
        }))}
        placeholder=""
        onChange={(i) => setPreference('pictures', devices[i].driver)}
      />
    </Setting>
  );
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
    <span className={styles.sample} style={colours} aria-hidden>
      <i className={styles.sampleBar} />
      <i className={styles.sampleList}>
        <b />
        <b data-chosen />
        <b />
        <b />
      </i>
      <i className={styles.sampleStage}>
        <i className={styles.sampleMap} />
        <i className={styles.sampleButton} />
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
