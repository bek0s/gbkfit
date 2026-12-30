// The CSS modules of the page. The first test checks that a module has exactly the classes that the
// code uses. The type checker cannot find a misspelt or an unused class. The other test checks that
// a module is in the layer of its folder (see layers.css), because a rule outside all layers would
// win over every other rule.
import { expect, test } from 'vitest';

const modules = import.meta.glob<string>('/web/**/*.module.css', {
  query: '?raw',
  import: 'default',
  eager: true,
});
const code = import.meta.glob<string>('/web/**/*.{ts,tsx}', {
  query: '?raw',
  import: 'default',
  eager: true,
});

const rulesOf = (path: string) => modules[path].replace(/\/\*[^]*?\*\//g, '');

// The classes of a module. Classes inside :global belong to a library and do not count.
const classesOf = (path: string) => {
  const own = rulesOf(path).replace(/:global\([^)]*\)/g, '');
  return new Set([...own.matchAll(/\.([a-z][\w-]*)/gi)].map(([, name]) => name));
};

// The classes that the code uses, by the path of their module
function classesUsed(): Map<string, Set<string>> {
  const used = new Map(Object.keys(modules).map((path) => [path, new Set<string>()]));
  for (const [file, text] of Object.entries(code)) {
    for (const [, name, from] of text.matchAll(/^import (\w+) from '\.\/(.*\.module\.css)';$/gm)) {
      const path = file.replace(/[^/]*$/, from);
      for (const [, key] of text.matchAll(new RegExp(`\\b${name}\\.(\\w+)`, 'g')))
        used.get(path)?.add(key);
    }
  }
  return used;
}

test('there are modules', () => {
  expect(Object.keys(modules).length).toBeGreaterThan(0);
});

test.each(Object.keys(modules))('%s is in the layer of its place', (path) => {
  const layer = path.startsWith('/web/shared/') ? 'parts' : 'screens';
  // Every line without an indent is the start or the end of the layer
  expect(rulesOf(path).match(/^\S.*/gm)).toEqual([`@layer ${layer} {`, '}']);
});

test.each([...classesUsed()])('%s has the classes used of it, and no others', (path, used) => {
  expect([...used].sort()).toEqual([...classesOf(path)].sort());
});
