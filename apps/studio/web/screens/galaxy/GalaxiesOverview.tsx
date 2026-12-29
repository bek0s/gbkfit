// The galaxies of the project at a glance, the screen of the section
// before any galaxy is opened: one row each (see BlockRow), with its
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
import { roleText, type ComponentTypes } from '@/entities/galaxy/parts';
import { useDefs, useLibrary } from '@/entities/library/queries';
import { asList, isObject, titled, type Defs, type Options } from '@/entities/library/schema';
import { settingOf, type Param, type Properties } from '@/entities/parameter/params';
import { useOptionalPiece, usePiece } from '@/entities/piece/queries';
import { useProjectPath } from '@/entities/project/place';
import { useBlockPath, useProject } from '@/entities/project/queries';
import {
  BlockRow,
  BlockTable,
  NoValue,
  TimeCell,
  timeOf,
  useReportRow,
  type Column,
  type RowValues,
  type TableRow,
} from '@/features/blocks/BlockTable';
import { useGalaxyParameters } from '@/shared/api/queries';
import type { Problem } from '@/shared/lib/problems';
import { unitText } from '@/shared/lib/units';
import { pieceColour } from '@/shared/ui/sheet/Piece';
import { NumberCell } from '@/shared/ui/table/Table';
import { Faint } from '@/shared/ui/text/Faint';
import { Cut } from '@/shared/ui/text/Cut';
import styles from './GalaxiesOverview.module.css';
import { valueText } from './sheet/Numbers';

const COLUMNS: Column[] = [
  { key: 'name', title: 'Galaxy', by: 'name' },
  { key: 'components', title: 'Components', by: 'components' },
  { key: 'light', title: 'Light', by: 'light' },
  { key: 'mass', title: 'Mass', by: 'the number of parts of the mass' },
  { key: 'distance', title: 'Distance', by: 'distance', numeric: true },
  { key: 'redshift', title: 'Redshift', by: 'redshift', numeric: true },
  { key: 'parameters', title: 'Parameters', by: 'the number of parameters', numeric: true },
  { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
];

export function GalaxiesOverview() {
  const project = useProjectPath();
  const info = useProject(project).data;
  const defs = useDefs();
  return (
    <section className="screen">
      <BlockTable
        id="galaxies"
        columns={COLUMNS}
        names={info?.names.galaxies ?? []}
        none="No galaxies yet"
      >
        {(row) => (
          <GalaxyRow
            project={project}
            hasParams={info?.names.params.includes(row.name) ?? false}
            defs={defs}
            modified={info?.pieceOf('galaxies', row.name)?.modified ?? null}
            {...row}
          />
        )}
      </BlockTable>
    </section>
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
  hasParams,
  defs,
  modified,
  focus,
  onValues,
}: {
  project: string;
  // Whether it has a params block (of its name), with the values of its
  // parameters
  hasParams: boolean;
  defs: Defs | undefined;
  // When its file last changed (ISO 8601; null: not known)
  modified: string | null;
} & TableRow) {
  const piece = usePiece(useBlockPath(project, 'galaxies', name)).data;
  const types = useLibrary().data?.component_types;
  const options = isObject(piece) ? piece : undefined;
  const paramsBlock = useOptionalPiece(useBlockPath(project, 'params', name), hasParams).data;
  const properties =
    isObject(paramsBlock) && isObject(paramsBlock.properties)
      ? (paramsBlock.properties as Properties)
      : {};
  const description = useGalaxyParameters(project, options);
  const described = description.isSuccess && !description.isPlaceholderData;
  const params = described ? description.data.parameters : null;
  const problems = described ? (description.data.problems as Problem[]) : [];
  const none = <NoValue reading={options === undefined} />;
  // (of what the library says: while it is to come; none if it failed)
  const later = <NoValue reading={!description.isError} />;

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
  const distance = options && params ? distanceOf(options, params, properties, defs) : null;
  const redshift = options ? (typeof options.redshift === 'number' ? options.redshift : 0) : null;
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
    <BlockRow project={project} folder="galaxies" name={name} focus={focus} problems={problems}>
      <td>
        {components.length > 0 ? (
          <span className={styles.parts}>
            {components.slice(0, PARTS_SHOWN).map((component, i) => (
              <span key={i} className={styles.part} title={componentName(component, i)}>
                <span className={styles.dot} style={{ background: `var(--${pieceColour(i)})` }} />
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
    </BlockRow>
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
function distanceOf(
  options: Options,
  params: Param[],
  properties: Properties,
  defs: Defs | undefined,
): { text: string; mpc: number | null } | null {
  if (!isObject(options.distance)) return null;
  const param = params.find((p) => p.owner.length === 1 && p.owner[0] === 'distance');
  if (!param)
    return {
      text: titled(defs, 'distance', String(options.distance.type)).label.toLowerCase(),
      mpc: null,
    };
  const setting = settingOf(properties, param);
  const value = setting.kind === 'fixed' || setting.kind === 'free' ? setting.values[0] : undefined;
  const unit = unitText(param.unit);
  return {
    text: unit ? `${valueText(setting)} ${unit}` : valueText(setting),
    mpc: param.unit === 'Mpc' && typeof value === 'number' ? value : null,
  };
}
