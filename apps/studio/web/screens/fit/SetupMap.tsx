// A diagram of a whole fit. Its columns are in the order in which the light goes: the galaxies,
// each with its components, the lenses, the observations, each with its kind, and the data that
// each observation is fitted to.
//
// A line joins an observation to the galaxies that it sees. If it sees only some components of a
// galaxy, the line names them. The lenses bend the light for every observation, so a line joins
// each lens to each observation.
//
// A click on a box opens its piece.
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { datasetOf } from '@/entities/fit/recipe/datasets';
import { IN_PLACE, itemLabel, itemsOf } from '@/entities/fit/recipe/items';
import { seenOf } from '@/entities/fit/recipe/seen';
import { useItemOptions } from '@/entities/fit/useItemOptions';
import { componentsOf } from '@/entities/galaxy/components';
import { piecesOf } from '@/entities/lens/pieces';
import { titled, type Defs } from '@/entities/library/schema';
import { go } from '@/entities/location/pageLocation';
import { inSentence } from '@/shared/lib/format';
import { isObject, type Options } from '@/shared/lib/options';
import { Note } from '@/shared/ui/state/Note';
import styles from './SetupMap.module.css';

// A line between two boxes, given by their keys. The label says e.g. which components are seen.
interface Link {
  from: string;
  to: string;
  label?: string;
  dashed?: boolean;
}

export function SetupMap({
  project,
  setup,
  defs,
}: {
  project: string;
  setup: Options;
  defs: Defs | undefined;
}) {
  const galaxyItems = itemsOf(setup, 'galaxies');
  const lensItems = itemsOf(setup, 'lenses');
  const observationItems = itemsOf(setup, 'observations');
  const galaxies = useItemOptions(project, setup, 'galaxies');
  const lenses = useItemOptions(project, setup, 'lenses');
  const observations = useItemOptions(project, setup, 'observations');
  const titleOf = (family: string, type: unknown) =>
    typeof type === 'string' ? inSentence(titled(defs, family, type).label) : '';
  // The name of each galaxy in the fit. The observations name the galaxies that they see.
  const galaxyNames = galaxyItems.map(
    (item, g) =>
      item.name ?? (typeof galaxies[g]?.name === 'string' ? (galaxies[g]!.name as string) : null),
  );

  const links: Link[] = [];
  observationItems.forEach((_, o) => {
    const seen = seenOf(setup, o);
    if (seen === null) galaxyItems.forEach((__, g) => links.push({ from: `g${g}`, to: `o${o}` }));
    else {
      // The components that the observation sees of each galaxy. Null if it sees the whole galaxy.
      const of = new Map<number, string[] | null>();
      for (const name of seen) {
        const [first, rest] = name.includes('.')
          ? [name.slice(0, name.indexOf('.')), name.slice(name.indexOf('.') + 1)]
          : [name, null];
        const whole = galaxyNames.indexOf(first);
        if (whole >= 0 && rest === null) of.set(whole, null);
        else if (whole >= 0 && rest !== null)
          of.set(whole, of.get(whole) === null ? null : [...(of.get(whole) ?? []), rest]);
        // In a fit with one galaxy, a component can be named without its galaxy
        else if (galaxyItems.length === 1)
          of.set(0, of.get(0) === null ? null : [...(of.get(0) ?? []), name]);
      }
      for (const [g, components] of of)
        links.push({
          from: `g${g}`,
          to: `o${o}`,
          label: components ? components.join(', ') : undefined,
        });
    }
    lensItems.forEach((__, l) => links.push({ from: `l${l}`, to: `o${o}`, dashed: true }));
    links.push({
      from: `d${o}`,
      to: `o${o}`,
      label: datasetOf(setup, o) === null ? undefined : 'fitted to',
      dashed: datasetOf(setup, o) === null,
    });
  });

  const columns: { key: string; title: string; boxes: ReactNode[] }[] = [
    {
      key: 'galaxies',
      title: 'Galaxies',
      boxes: galaxyItems.map((item, g) => (
        <Box
          key={g}
          id={`g${g}`}
          title={itemLabel(item)}
          sub={
            galaxies[g]
              ? componentsOf(galaxies[g]!)
                  .map((c) => (typeof c.name === 'string' ? c.name : titleOf('component', c.type)))
                  .join(' · ')
              : '…'
          }
          onOpen={
            item.piece !== null
              ? () => go({ kind: 'piece', folder: 'galaxies', name: item.piece! })
              : undefined
          }
        />
      )),
    },
    ...(lensItems.length
      ? [
          {
            key: 'lenses',
            title: 'Lenses',
            boxes: lensItems.map((item, l) => (
              <Box
                key={l}
                id={`l${l}`}
                title={itemLabel(item)}
                sub={
                  piecesOf(lenses[l] ?? {})
                    .map((p) => titleOf('lens_piece', p.type))
                    .join(' · ') || '…'
                }
                onOpen={
                  item.piece !== null
                    ? () => go({ kind: 'piece', folder: 'lenses', name: item.piece! })
                    : undefined
                }
              />
            )),
          },
        ]
      : []),
    {
      key: 'observations',
      title: 'Observations',
      boxes: observationItems.map((item, o) => (
        <Box
          key={o}
          id={`o${o}`}
          title={itemLabel(item)}
          sub={titleOf('observation', observations[o]?.type) || '…'}
          onOpen={
            item.piece !== null
              ? () => go({ kind: 'piece', folder: 'observations', name: item.piece! })
              : undefined
          }
        />
      )),
    },
    {
      key: 'data',
      title: 'Datasets',
      boxes: observationItems.map((_, o) => {
        const dataset = datasetOf(setup, o);
        return typeof dataset === 'string' ? (
          <Box
            key={o}
            id={`d${o}`}
            title={dataset}
            sub="a dataset"
            onOpen={() => go({ kind: 'piece', folder: 'datasets', name: dataset })}
          />
        ) : isObject(dataset) ? (
          <Box key={o} id={`d${o}`} title={IN_PLACE} sub="a dataset" />
        ) : (
          <Box key={o} id={`d${o}`} title="no dataset" sub="a model alone" none />
        );
      }),
    },
  ];

  return (
    <Lines links={links}>
      {columns.map((column) => (
        <div key={column.key} className={styles.column}>
          <h2>{column.title}</h2>
          {column.boxes.length ? column.boxes : <Note inline>None</Note>}
        </div>
      ))}
    </Lines>
  );
}

// A box of the diagram, with the name of a piece and what it is. A click opens the piece.
function Box({
  id,
  title,
  sub,
  onOpen,
  none = false,
}: {
  id: string;
  title: string;
  sub: string;
  onOpen?: () => void;
  none?: boolean;
}) {
  return (
    <button
      type="button"
      className={styles.box}
      data-box={id}
      data-none={none || undefined}
      disabled={!onOpen}
      title={onOpen ? `Open ${title}` : undefined}
      onClick={onOpen}
    >
      <b>{title}</b>
      <small>{sub}</small>
    </button>
  );
}

// The columns of the diagram, and the lines between their boxes. A line goes from the side of a box
// to the facing side of another. The lines are drawn again when a box moves.
function Lines({ links, children }: { links: Link[]; children: ReactNode }) {
  const area = useRef<HTMLDivElement>(null);
  const [paths, setPaths] = useState<
    { d: string; label?: string; x: number; y: number; dashed?: boolean }[]
  >([]);
  const key = JSON.stringify(links);
  useLayoutEffect(() => {
    const element = area.current;
    if (!element) return;
    const measure = () => {
      const origin = element.getBoundingClientRect();
      const boxOf = (id: string) =>
        element.querySelector<HTMLElement>(`[data-box="${id}"]`)?.getBoundingClientRect();
      setPaths(
        links.flatMap((link) => {
          const [a, b] = [boxOf(link.from), boxOf(link.to)];
          if (!a || !b) return [];
          // Each line starts at the side that faces the other box
          const leftToRight = a.left < b.left;
          const x1 = (leftToRight ? a.right : a.left) - origin.left;
          const x2 = (leftToRight ? b.left : b.right) - origin.left;
          const y1 = a.top + a.height / 2 - origin.top;
          const y2 = b.top + b.height / 2 - origin.top;
          const mid = (x1 + x2) / 2;
          return [
            {
              d: `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`,
              label: link.label,
              x: mid,
              y: (y1 + y2) / 2,
              dashed: link.dashed,
            },
          ];
        }),
      );
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- the list of links is always new
  }, [key]);
  return (
    <div ref={area} className={styles.map}>
      <svg className={styles.lines} aria-hidden="true">
        {paths.map((p, i) => (
          <path key={i} d={p.d} data-dashed={p.dashed || undefined} />
        ))}
      </svg>
      {children}
      {paths.map((p, i) =>
        p.label ? (
          <span key={i} className={styles.label} style={{ left: p.x, top: p.y }}>
            {p.label}
          </span>
        ) : null,
      )}
    </div>
  );
}
