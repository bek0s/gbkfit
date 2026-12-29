// The CSS modules of the page. The classes taken from each are those that it
// has: the types know a module only as names, so neither a class misspelt
// nor one left behind is an error of theirs. And each is in the layer of its
// place (see layers.css): a rule in none would win over all of them.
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

// But those of a library, which are global
const classesOf = (path: string) => {
  const own = rulesOf(path).replace(/:global\([^)]*\)/g, '');
  return new Set([...own.matchAll(/\.([a-z][\w-]*)/gi)].map(([, name]) => name));
};

// The classes used of each module, by the path of the module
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
  // What begins a line, not within anything
  expect(rulesOf(path).match(/^\S.*/gm)).toEqual([`@layer ${layer} {`, '}']);
});

test.each([...classesUsed()])('%s has the classes used of it, and no others', (path, used) => {
  expect([...used].sort()).toEqual([...classesOf(path)].sort());
});
