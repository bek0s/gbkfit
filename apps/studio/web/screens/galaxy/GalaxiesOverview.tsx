// The galaxies of the project at a glance, the screen of the section
// before any galaxy is opened: one row each (see PieceRow), with its
// components (their kinds, in their colours of its screen; their names on
// hover), the light they give (their light, as its screen says it),
// its mass (its gravity and how many parts; the parts on hover), its
// distance and redshift, how many parameters it has, and when its file
// last changed; a sign after its name says the worst of its problems,
// all of them on hover. What the library says of it (its parameters and
// problems) is of the galaxy as saved. A click on the head of a column
// sorts by it, as the page remembers.
import { useMemo } from 'react';
import { componentName, componentsOf } from '@/entities/galaxy/components';
import { distanceOf } from '@/entities/galaxy/distance';
import { roleText, type ComponentTypes } from '@/entities/galaxy/parts';
import { useGalaxyDescription } from '@/entities/galaxy/queries';
import { useDefs, useLibrary } from '@/entities/library/queries';
import { titled, type Defs } from '@/entities/library/schema';
import type { Param, Properties } from '@/entities/parameter/param';
import { settingText } from '@/entities/parameter/text';
import { usePiece } from '@/entities/piece/queries';
import { useProjectPath } from '@/entities/location/pageLocation';
import { useProject } from '@/entities/project/queries';
import {
  PieceRow,
  PieceTable,
  NoValue,
  rowProblems,
  TimeCell,
  timeOf,
  useReportRow,
  useRowDescribed,
  type TableColumn,
  type RowValues,
  type TableRow,
} from '@/features/pieces/PieceTable';
import { partColour } from '@/shared/design/palette';
import { asList, isObject, type Options } from '@/shared/lib/options';
import { unitText } from '@/shared/lib/units';
import { NumberCell } from '@/shared/ui/table/Table';
import { Faint } from '@/shared/ui/text/Faint';
import { Cut } from '@/shared/ui/text/Cut';
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';
import styles from './GalaxiesOverview.module.css';

const COLUMNS: TableColumn[] = [
  { key: 'name', title: 'Galaxy', by: 'name' },
  { key: 'components', title: 'Components', by: 'components' },
  { key: 'light', title: 'Light', by: 'light' },
  { key: 'mass', title: 'Mass', by: 'the number of parts of the mass' },
  { key: 'distance', title: 'Distance', by: 'distance', numeric: true, isDescribed: true },
  { key: 'redshift', title: 'Redshift', by: 'redshift', numeric: true },
  {
    key: 'parameters',
    title: 'Parameters',
    by: 'the number of parameters',
    numeric: true,
    isDescribed: true,
  },
  { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
];

export function GalaxiesOverview() {
  const project = useProjectPath();
  const info = useProject(project).data;
  const defs = useDefs();
  return (
    <ScreenFrame>
      <PieceTable
        id="galaxies"
        columns={COLUMNS}
        names={info?.names.galaxies ?? []}
        none="No galaxies yet"
      >
        {(row) => (
          <GalaxyRow
            project={project}
            defs={defs}
            modified={info?.pieceOf('galaxies', row.name)?.modified ?? null}
            {...row}
          />
        )}
      </PieceTable>
    </ScreenFrame>
  );
}

// The most components a row shows (the others counted, named on hover),
// and the longest text of its light shown whole (characters): a galaxy of
// many keeps the table in the window
const PARTS_SHOWN = 4;
const LIGHT_CAP = 40;

function GalaxyRow({
  project,
  name,
  defs,
  modified,
  focus,
  isSortedByDescribed,
  onValues,
}: {
  project: string;
  defs: Defs | undefined;
  // When its file last changed (ISO 8601; null: not known)
  modified: string | null;
} & TableRow) {
  const piece = usePiece(project, 'galaxies', name);
  const types = useLibrary().data?.component_types;
  const options = piece.data?.content;
  const properties = piece.data?.values ?? {};
  const { ref, isDescribed } = useRowDescribed({ isSortedByDescribed });
  const described = useGalaxyDescription(
    options && isDescribed ? { project, content: options } : null,
  );
  const params = described.isCurrent ? described.data?.parameters : undefined;
  const problems = rowProblems(piece, described);
  const none = <NoValue reading={piece.isPending} />;
  // (of what the library says: while it is to come; none if it failed)
  const later = <NoValue reading={!piece.isError && !described.isError} />;

  const components = options ? componentsOf(options) : [];
  const kinds = components.map(
    (component) => titled(defs, 'component', String(component.type)).label,
  );
  const light = options ? lightOf(types, components) : null;
  const mass = options ? asList(options.mass) : [];
  const gravity = titled(
    defs,
    'gravity',
    String((isObject(options?.gravity) && options.gravity.type) || 'newton'),
  ).label;
  const distance = options && params ? distanceText(options, params, properties, defs) : null;
  const given = options && (options.redshift ?? 0);
  const redshift = typeof given === 'number' ? given : null;
  // (what the row sorts by)
  const time = timeOf(modified);
  const kindsText = kinds.join(', ') || null;
  const row = useMemo<RowValues>(
    () => ({
      name,
      components: kindsText,
      light,
      mass: mass.length || null,
      distance: distance?.mpc ?? null,
      redshift,
      parameters: params?.length ?? null,
      modified: time,
    }),
    [name, kindsText, light, mass.length, distance?.mpc, redshift, params?.length, time],
  );
  useReportRow(name, row, onValues);
  return (
    <PieceRow
      ref={ref}
      project={project}
      folder="galaxies"
      name={name}
      focus={focus}
      problems={problems}
    >
      <td>
        {components.length > 0 ? (
          <span className={styles.parts}>
            {components.slice(0, PARTS_SHOWN).map((component, i) => (
              <span key={i} className={styles.part} title={componentName(component, i)}>
                <span className={styles.dot} style={{ background: `var(--${partColour(i)})` }} />
                {kinds[i]}
              </span>
            ))}
            {components.length > PARTS_SHOWN && (
              <Faint
                title={components
                  .slice(PARTS_SHOWN)
                  .map(
                    (component, i) =>
                      `${componentName(component, PARTS_SHOWN + i)}, ${kinds[PARTS_SHOWN + i]}`,
                  )
                  .join('\n')}
              >
                +{components.length - PARTS_SHOWN}
              </Faint>
            )}
          </span>
        ) : (
          none
        )}
      </td>
      <td>{light ? <Cut max={LIGHT_CAP} title={light} /> : none}</td>
      <td>
        {mass.length > 0 ? (
          <span
            title={mass
              .map(
                (part, i) =>
                  `${part.name ?? `part ${i + 1}`}, ${titled(defs, 'mass_component', String(part.type)).label}`,
              )
              .join('\n')}
          >
            {gravity}, {mass.length} {mass.length === 1 ? 'part' : 'parts'}
          </span>
        ) : (
          none
        )}
      </td>
      <NumberCell title={options && !options.distance ? 'none: angles only' : undefined}>
        {distance?.text ?? (options?.distance ? later : none)}
      </NumberCell>
      <NumberCell>{redshift ?? none}</NumberCell>
      <NumberCell>{params?.length ?? later}</NumberCell>
      <TimeCell time={modified} />
    </PieceRow>
  );
}

// The light of the components, as the screen of a galaxy says it (e.g.
// 'lines hi21', 'continuum', 'dust'; see roleText): each once (none: they
// have none)
function lightOf(types: ComponentTypes | undefined, components: Options[]): string | null {
  const texts = components.map((component) => roleText(types, component));
  return [...new Set(texts)].join(', ') || null;
}

// The distance of a galaxy, as the screen of a galaxy says it: the value
// of its parameter of distance (and it in Mpc, what the column sorts by),
// or the kind of its distance, if it has no such parameter (none: it has
// no distance, its lengths are angles)
function distanceText(
  options: Options,
  params: Param[],
  properties: Properties,
  defs: Defs | undefined,
): { text: string; mpc: number | null } | null {
  if (!isObject(options.distance)) return null;
  const distance = distanceOf(params, properties);
  if (distance === null)
    return {
      text: titled(defs, 'distance', String(options.distance.type)).label.toLowerCase(),
      mpc: null,
    };
  const { param, setting, mpc } = distance;
  const unit = unitText(param.unit);
  return { text: unit ? `${settingText(setting)} ${unit}` : settingText(setting), mpc };
}
