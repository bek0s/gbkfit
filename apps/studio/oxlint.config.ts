import { readdirSync } from 'node:fs';
import { defineConfig, type OxlintOverride } from 'oxlint';

// The layers of the page: app -> screens -> features -> entities -> shared.
// A file imports from the layers below its own and, in these three, from the
// folders of its layer before its own. No screen imports another, and
// nothing imports app.
const FOLDERS = {
  shared: ['api', 'lib', 'design', 'ui', 'plot', 'map', 'figure'],
  entities: [
    'evaluation',
    'project',
    'piece',
    'library',
    'parameter',
    'response',
    'galaxy',
    'lens',
    'dataset',
    'observation',
    'run',
    'fit',
    'comparison',
  ],
  features: [
    'viewers',
    'data-files',
    'parameters',
    'options',
    'projects',
    'drafts',
    'blocks',
    'fits',
    'board',
  ],
};
const ABOVE = {
  shared: ['@/entities/**', '@/features/**', '@/screens/**', '@/app/**'],
  entities: ['@/features/**', '@/screens/**', '@/app/**'],
  features: ['@/screens/**', '@/app/**'],
  screens: ['@/screens/**', '@/app/**'],
  app: ['@/app/**'],
};

// A folder without a place in the order would have no rule
for (const [layer, inOrder] of Object.entries(FOLDERS)) {
  const found = readdirSync(new URL(`./web/${layer}`, import.meta.url));
  const missing = found.filter((folder) => !inOrder.includes(folder));
  if (missing.length > 0)
    throw new Error(`web/${layer}: ${missing.join(', ')} not in FOLDERS (oxlint.config.ts)`);
}

// What a file may not import: folders out of the order, and its own folder by
// the alias; or a path that leads out of its folder
function noImports(outOfOrder: string[], outside: string): OxlintOverride['rules'] {
  const patterns = [
    { group: outOfOrder, message: 'Out of the order of the layers (see oxlint.config.ts).' },
    { regex: outside, message: 'Another folder is imported by the alias @/.' },
  ];
  return { 'no-restricted-imports': ['error', { patterns }] };
}

// The rules of the files of a folder, and of the files of the folders in it
const rulesOf = (folder: string, outOfOrder: string[]): OxlintOverride[] => [
  { files: [`web/${folder}/*`], rules: noImports(outOfOrder, '^\\.\\./') },
  { files: [`web/${folder}/*/**`], rules: noImports(outOfOrder, '^\\.\\./\\.\\./') },
];

const LAYERS: OxlintOverride[] = [
  ...(['shared', 'entities', 'features'] as const).flatMap((layer) =>
    FOLDERS[layer].flatMap((folder, i) =>
      rulesOf(`${layer}/${folder}`, [
        ...ABOVE[layer],
        ...FOLDERS[layer].slice(i).map((other) => `@/${layer}/${other}/**`),
      ]),
    ),
  ),
  ...rulesOf('screens/*', ABOVE.screens),
  ...rulesOf('app', ABOVE.app),
  // What the page knows of things draws nothing
  {
    files: ['web/entities/**'],
    rules: { 'react/jsx-filename-extension': ['error', { extensions: ['.jsx'] }] },
  },
];

export default defineConfig({
  plugins: ['react', 'typescript', 'import', 'jsx-a11y', 'unicorn', 'oxc'],
  categories: { correctness: 'error' },
  options: { reportUnusedDisableDirectives: 'error' },
  rules: {
    'import/no-cycle': 'error',
    'react/rules-of-hooks': 'error',
    'typescript/consistent-type-imports': 'error',

    // What the React Compiler asks for, which the page does not use
    'react/refs': 'off',
    'react/set-state-in-effect': 'off',
    'react/preserve-manual-memoization': 'off',

    // The elements of the browser look different from those of the Studio
    'jsx-a11y/prefer-tag-over-role': 'off',
    // What takes the focus as it appears is opened by the user, to type in it
    'jsx-a11y/no-autofocus': 'off',
    'jsx-a11y/label-has-associated-control': ['error', { controlComponents: ['NumberInput'] }],
    // The elements that the rule leaves out by default, and the empty cells
    // of a table
    'jsx-a11y/control-has-associated-label': [
      'error',
      { ignoreElements: ['audio', 'canvas', 'embed', 'input', 'textarea', 'tr', 'video', 'td'] },
    ],
  },
  overrides: LAYERS,
});
