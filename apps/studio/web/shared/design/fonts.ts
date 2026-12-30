// The fonts of the Studio and the roles of its texts. A role sets the weight, the size, the line
// height and the family of a text. A style sheet uses a role by its CSS variable, e.g. font:
// var(--text-label). The sizes of Mantine are taken from the roles too (see theme.ts).
//
// There are two weights, 400 and 600. To change a font, change its imports and its family here. To
// change how a kind of text looks, change its role.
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
  // The title of a page, e.g. of the home page of a project
  title: { weight: 600, size: 20, line: 1.25, family: 'sans' },
  // The title of a dialog, or of a picture with nothing in it
  subtitle: { weight: 600, size: 16, line: 1.25, family: 'sans' },
  // The name of the shown piece, in the bar at the top
  name: { weight: 600, size: 15, line: 1.25, family: 'sans' },
  // The title of a section, a picture or a setting
  heading: { weight: 600, size: 13, line: 1.3, family: 'sans' },
  // Text to read, the rows of lists and menus, and tabs
  body: { weight: 400, size: 13, line: 1.45, family: 'sans' },
  // The text of controls such as buttons and fields, and their labels
  label: { weight: 400, size: 13, line: 1.4, family: 'sans' },
  // A remark beside something, the name over a group, and the head of a column
  caption: { weight: 400, size: 12, line: 1.35, family: 'sans' },
  // Values such as numbers and the names of files
  data: { weight: 400, size: 13, line: 1.4, family: 'sans' },
  // Values beside other values, such as units, counts and readouts
  'data-small': { weight: 400, size: 12, line: 1.35, family: 'sans' },
  // The numbers along the axes of a picture
  tick: { weight: 400, size: 11, line: 1.25, family: 'sans' },
  // The text of a file, e.g. a log or a header
  code: { weight: 400, size: 12, line: 1.55, family: 'mono' },
} satisfies Record<string, Role>;

// The CSS variables of the families (--sans, --mono) and of the roles (--text-<role>)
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
