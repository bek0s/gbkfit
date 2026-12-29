// The type of the Studio, the one place where it is set: the fonts (the
// faces loaded, and their families: sans, and mono for the text of files),
// and the roles of its text (its type scale), each a weight, a size, a
// line height and a family. Every text of the page has a role, as the CSS
// variable --text-<role> (a value of the property font; e.g. font:
// var(--text-label), in styles.css), and Mantine's sizes are those of the
// roles (see theme.ts). Two weights, 400 and 600 (some texts make their
// role bold, e.g. a name in a list); all text in sentence case. To change
// a font: its face here (the files of @fontsource), and its family; to
// change how a kind of text looks: its role.
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/600.css';
import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/600.css';

export const FONTS = {
  sans: '"IBM Plex Sans", "Helvetica Neue", Helvetica, sans-serif',
  mono: '"IBM Plex Mono", ui-monospace, Menlo, monospace',
};

type Role = { weight: 400 | 600; size: number; line: number; family: keyof typeof FONTS };

export const TYPE = {
  // the title of a page (e.g. Home's, of a project)
  title: { weight: 600, size: 20, line: 1.25, family: 'sans' },
  // the title of a dialog or of an empty stage
  subtitle: { weight: 600, size: 16, line: 1.25, family: 'sans' },
  // the name of what the screen shows, in the bar
  name: { weight: 600, size: 15, line: 1.25, family: 'sans' },
  // the title of a section, of a picture, of a setting
  heading: { weight: 600, size: 13, line: 1.3, family: 'sans' },
  // text to read, the rows of lists and menus, tabs
  body: { weight: 400, size: 13, line: 1.45, family: 'sans' },
  // the text of controls (buttons, fields, choices) and their labels
  label: { weight: 400, size: 13, line: 1.4, family: 'sans' },
  // what is said of a thing beside it, the name over a group, the head of
  // a column
  caption: { weight: 400, size: 12, line: 1.35, family: 'sans' },
  // values: numbers, names of files and keys
  data: { weight: 400, size: 13, line: 1.4, family: 'sans' },
  // values beside others: units, counts, readouts
  'data-small': { weight: 400, size: 12, line: 1.35, family: 'sans' },
  // the numbers of the axes of a picture
  tick: { weight: 400, size: 11, line: 1.25, family: 'sans' },
  // the text of a file (a recipe, a log, a header)
  code: { weight: 400, size: 12, line: 1.55, family: 'mono' },
} satisfies Record<string, Role>;

// The CSS variables of the type: the families (--sans, --mono), and the
// roles (--text-<role>)
export function typeVariables(): Record<string, string> {
  return {
    ...Object.fromEntries(Object.entries(FONTS).map(([name, family]) => [`--${name}`, family])),
    ...Object.fromEntries(
      Object.entries(TYPE).map(([name, { weight, size, line, family }]) => [
        `--text-${name}`,
        `${weight} ${size}px/${line} var(--${family})`,
      ]),
    ),
  };
}
