// The settings of the user. The rail and Go to open this dialog. It has these sections:
// - Appearance: the colour scheme, which is light, dark or that of the system (see theme.ts), and
// the theme, with a sample of the Studio for each.
// - Layout: the side of the page that the sheet of a screen is on.
// - Maps: the colour map of the values in maps, and whether it is inverted. The colour bar of a map
// has the same choice.
// - Hardware: the device that renders the pictures of models.
//
// The server keeps these preferences in a file in the folder of the user (see api/preferences.ts).
// The dialog names the file, or says why the preferences could not be kept, e.g. as the file was
// edited by hand and is no longer valid JSON.
import {
  useComputedColorScheme,
  useMantineColorScheme,
  type MantineColorScheme,
} from '@mantine/core';
import clsx from 'clsx';
import { useEffect, useId, useState, type CSSProperties, type ReactNode } from 'react';
import { deviceName, deviceOf, isDriver, memoryText } from '@/entities/library/devices';
import { useDevices } from '@/entities/library/queries';
import { setPreference, usePreference, usePreferencesStatus } from '@/shared/api/preferences';
import { COLOUR_MAPS, gradientOf, setColourMap, stopsOf, useColourMap } from '@/shared/design/ramp';
import { STEPS, THEMES, type Scheme } from '@/shared/design/palette';
import { setTheme, useTheme } from '@/shared/design/theme';
import { useTokens } from '@/shared/design/tokens';
import type { Options } from '@/shared/lib/options';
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

// Gives the icon of the browser tab the accent of the theme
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

// A setting with its name, its description and its control
function Setting({ name, help, children }: { name: string; help?: string; children: ReactNode }) {
  return (
    <section className={styles.setting}>
      <h3>{name}</h3>
      {help && <p>{help}</p>}
      {children}
    </section>
  );
}

// One of several choices, shown by a sample. It is a hidden radio button of the browser, so that
// its keys work.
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

// The choice of the device that renders the pictures. If none is chosen, it is the default of the
// server. If the chosen card is gone, it is the processor. The server does the same.
function Hardware() {
  const devices = useDevices().data ?? [];
  const driver = usePreference<Options | null>('pictures', isDriver, null);
  const chosen = driver
    ? (deviceOf(devices, driver) ?? devices[0])
    : devices.find((device) => device.is_default);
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

// A sample of a theme in a colour scheme. It is a small Studio with its bar, a panel with rows, one
// of them chosen, a map of a galaxy in the colour map of the theme, and a button in the accent.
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

// Draws the mark of the logo (see icons.tsx) in a colour as the icon of the browser tab
function markTab(colour: string) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${colour}" stroke-width="1.8"><ellipse cx="12" cy="12" rx="10" ry="4.5" transform="rotate(-30 12 12)"/><circle cx="12" cy="12" r="2.2"/></svg>`;
  const link = document.querySelector<HTMLLinkElement>('link[rel="icon"]');
  if (link) link.href = `data:image/svg+xml,${encodeURIComponent(svg)}`;
}
