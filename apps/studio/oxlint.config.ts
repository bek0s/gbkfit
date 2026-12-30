import { readdirSync } from 'node:fs';
import { defineConfig, type OxlintOverride } from 'oxlint';

// The layers of the page, from top to bottom: app, screens, features, entities, shared. A file
// imports only from the layers below its own. In features, entities and shared it can also import
// from the folders that come before its own folder in these lists. No screen imports another
// screen.
const FOLDERS = {
  shared: ['api', 'lib', 'design', 'ui', 'plot', 'map', 'figure'],
  entities: [
    'evaluation',
    'project',
    'location',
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
    'renewal',
  ],
  features: [
    'viewers',
    'data-files',
    'parameters',
    'parts',
    'options',
    'projects',
    'drafts',
    'pieces',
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

// Without this check a folder that is not in the lists would have no rules
for (const [layer, inOrder] of Object.entries(FOLDERS)) {
  const found = readdirSync(new URL(`./web/${layer}`, import.meta.url));
  const missing = found.filter((folder) => !inOrder.includes(folder));
  if (missing.length > 0)
    throw new Error(`web/${layer}: ${missing.join(', ')} not in FOLDERS (oxlint.config.ts)`);
}

// Only entities/ and shared/api/ send requests to the server. No other file may import these
// functions.
const CALLS = {
  group: ['@/shared/api/client'],
  importNames: ['call', 'upload', 'tokenUrl'],
  message: 'The server is asked in entities/.',
};

// The imports that the files of a folder may not have: from folders that are not below it, from
// another folder by a relative path, and, outside entities/, the functions that send requests
function noImports(folder: string, outOfOrder: string[], outside: string): OxlintOverride['rules'] {
  const patterns = [
    { group: outOfOrder, message: 'Out of the order of the layers (see oxlint.config.ts).' },
    { regex: outside, message: 'Another folder is imported by the alias @/.' },
    ...(folder.startsWith('entities/') ? [] : [CALLS]),
  ];
  return { 'no-restricted-imports': ['error', { patterns }] };
}

// The rules for the files of a folder and for the files of its subfolders
const rulesOf = (folder: string, outOfOrder: string[]): OxlintOverride[] => [
  { files: [`web/${folder}/*`], rules: noImports(folder, outOfOrder, '^\\.\\./') },
  { files: [`web/${folder}/*/**`], rules: noImports(folder, outOfOrder, '^\\.\\./\\.\\./') },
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
  // The files of entities/ draw nothing, so they have no JSX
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

    // These rules are for the React Compiler, which the page does not use
    'react/refs': 'off',
    'react/set-state-in-effect': 'off',
    'react/preserve-manual-memoization': 'off',

    // The page draws its own controls, which look different from the elements of the browser
    'jsx-a11y/prefer-tag-over-role': 'off',
    // An element with autofocus appears because the user opened it to type in it
    'jsx-a11y/no-autofocus': 'off',
    'jsx-a11y/label-has-associated-control': ['error', { controlComponents: ['NumberInput'] }],
    // The elements that the rule ignores by default, and the empty cells of a table
    'jsx-a11y/control-has-associated-label': [
      'error',
      { ignoreElements: ['audio', 'canvas', 'embed', 'input', 'textarea', 'tr', 'video', 'td'] },
    ],
  },
  overrides: LAYERS,
});
