// The recipe of a new run, a tab of its sheet: its datasets, what it is
// fitted to, each with the observation of the model that it is compared
// with (at its place in the section datasets); its model: the galaxies and
// the lenses it puts in place, each a piece of the project (by a name in
// the fit when there are several: its parameters are then named after it),
// and its observations, how the model is seen; and their likelihood. Then
// its fitter, a fitter of the project (see FitterScreen) or one written in
// the fit, of a type and its options, a row each; and the bootstrap of its
// errors (see Bootstrap).
//
// The runs of a fit are of the same data and model: once it has one (see
// useSharedChanges), these are only read here, and changed in a new fit; the
// fitter and the bootstrap can differ. The words of the setups (of:, use:)
// stay in the file (see recipe.ts).
import { useQueries } from '@tanstack/react-query';
import { useState, type ReactNode } from 'react';
import { api, data, type SetupParamInfo } from '../../api/client';
import {
  blockPath,
  keys,
  useDescribeObservation,
  useFitterKinds,
  usePiece,
  useProject,
  type useSetupDescription,
} from '../../api/queries';
import { inSentence, significant } from '../../components/format';
import { OptionRows, type RowsContext } from '../../components/OptionRows';
import { ProblemField } from '../../components/Problems';
import {
  isObject,
  memberOf,
  propertiesOf,
  retyped,
  titled,
  titleOf,
  typesOf,
  type Defs,
} from '../../components/schema';
import { freeName } from '../../components/names';
import { keyName } from '../../components/params';
import { DatasetThumbnail } from '../../components/Thumbnail';
import { Button } from '../../components/ui/basics';
import { Choices } from '../../components/ui/inputs';
import { countText, MoreRows } from '../../components/ui/more';
import type { MenuEntry } from '../../components/ui/overlays';
import { AddMenu, nothingToAdd, PieceBlock, PieceHead } from '../../components/ui/pieces';
import { ChoiceBox, Fact, Row } from '../../components/ui/rows';
import { unitText } from '../../components/units';
import { BLOCK_ICONS } from '../../shell/blockIcons';
import { useStudio } from '../../studio';
import type { EditedBlock } from '../editing';
import { componentsOf } from '../galaxy/options';
import { piecesOf } from '../lens/options';
import { BootstrapBlock } from './Bootstrap';
import { FitterOptionRows, fitterOptionsText, fitterTypeEntries, useFitterOptions } from './fitter';
import { GalaxyPicture } from './pictures';
import {
  datasetOf,
  depthText,
  IN_PLACE,
  isRenamed,
  itemLabel,
  itemsOf,
  layeredPieces,
  ownProperties,
  seenOf,
  withDataset,
  withDatasetsSwapped,
  withItemName,
  withItems,
  withMissingResidual,
  withObservation,
  withoutItem,
  withoutKey,
  withoutObservation,
  withSeen,
  type Item,
  type Options,
  type Section,
} from './recipe';
import type { SharedChanges } from './Runs';

// A parameter of the setup, as the server describes it (see SetupInfo):
// owner, the option of the setup that makes it (e.g. ['galaxies', 0,
// 'components', 1])
export type SetupParam = SetupParamInfo;

type Description = NonNullable<ReturnType<typeof useSetupDescription>['data']>;

// The sampling of an observation of the fit as the library makes it (the
// data win: e.g. the grid of its data; see the server's SetupInfo)
type Sampling = Description['observations'][number];

// The errors of the data of an observation of the fit, of each item, as
// the fit counts them (null: no data, or mock data; see the server's
// SetupInfo)
type DataErrors = Description['errors'][number];

// The size of the picture of a piece on its line (px)
const MARK = 26;

// What the blocks of the recipe share
interface BlockProps {
  project: string;
  setup: Options;
  draft: EditedBlock;
  defs: Defs | undefined;
  // (whether they are only read: the data and the model of a fit with runs)
  isFixed: boolean;
}

export function RecipeTab({
  project,
  setup,
  draft,
  params,
  description,
  valued,
  galaxies,
  shared,
  onNewFit,
}: {
  project: string;
  setup: Options;
  draft: EditedBlock;
  params: SetupParam[];
  description: Description | undefined;
  valued: Set<string>;
  // The options of each galaxy of the fit, in its order (null: not read)
  galaxies: (Options | null)[];
  // The run whose data and model the next ones have, and what changed in
  // them since (null: the fit has no run yet)
  shared: SharedChanges | null;
  // What makes a fit of this recipe, without runs
  onNewFit: () => void;
}) {
  const { defs, blocks } = draft;
  const isFixed = shared !== null;
  const block = { project, setup, draft, defs, isFixed };
  const samplings = description?.observations ?? [];
  const items = { ...block, params, valued, galaxies };
  return (
    <div className="recipe">
      {shared && (
        <RecipeHead
          title="Same in every run"
          action={<Button onClick={onNewFit}>Change in new fit</Button>}
        >
          {shared.changed.length > 0 && (
            <p className="recipe-changed">
              Changed since {shared.since}: {shared.changed.join(', ')}
            </p>
          )}
        </RecipeHead>
      )}
      <DatasetsBlock {...block} all={blocks.datasets ?? []} samplings={samplings} />
      <ItemsBlock {...items} section="galaxies" all={blocks.galaxies ?? []} />
      <ItemsBlock {...items} section="lenses" all={blocks.lenses ?? []} />
      <ObservationsBlock
        {...block}
        all={blocks.observations ?? []}
        valued={valued}
        galaxies={galaxies}
        samplings={samplings}
        errors={description?.errors ?? []}
      />
      <LikelihoodBlock {...block} />
      {shared && <RecipeHead title="Can differ between runs" />}
      {defs && <FitterBlock project={project} setup={setup} draft={draft} defs={defs} />}
      {defs && (
        <BootstrapBlock project={project} setup={setup} draft={draft} blocks={blocks} defs={defs} />
      )}
    </div>
  );
}

// The head of a part of the recipe: what its blocks have in common, and
// what is done with them all
function RecipeHead({
  title,
  action,
  children,
}: {
  title: string;
  action?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className="recipe-head">
      <h2>{title}</h2>
      {action}
      {children}
    </div>
  );
}

// A piece of the recipe: its line (its picture, or the sign of its kind; its
// name, what it is, and at its end its menu, or, only read, what opens it),
// which unfolds what the fit has of it
function Piece({
  folder,
  kind,
  name,
  piece,
  type,
  picture,
  path,
  catches,
  isFixed,
  menu,
  onRename,
  taken,
  children,
}: {
  folder: string;
  // (what it is called, e.g. 'galaxy')
  kind: string;
  name: string;
  // (the block of the project that it is; null: written in the fit)
  piece: string | null;
  type: ReactNode;
  picture?: ReactNode;
  // The path of its problems (and of others that it takes while folded)
  path: (string | number)[];
  catches?: (string | number)[];
  isFixed: boolean;
  menu: MenuEntry[];
  // (taken: the names that it cannot have)
  onRename?: (name: string) => void;
  taken?: string[];
  children: ReactNode;
}) {
  const { go } = useStudio();
  const [isOpen, setIsOpen] = useState(false);
  const open = piece === null ? undefined : () => go({ kind: 'block', folder, name: piece });
  return (
    <div className="sh-piece" data-open={isOpen || undefined}>
      <ProblemField path={path} catches={catches} label={`The ${kind} ${name}`}>
        <PieceHead
          kind={kind}
          name={name}
          type={type}
          mark={<span className="recipe-mark">{picture ?? BLOCK_ICONS[folder]}</span>}
          open={isOpen}
          onFold={() => setIsOpen(!isOpen)}
          onRename={isFixed ? undefined : onRename}
          taken={taken}
          eye={null}
          menu={
            isFixed ? [] : [...(open ? [{ label: `Open ${piece}`, onClick: open }] : []), ...menu]
          }
          menuTitle={`The ${kind} ${name}`}
          end={
            isFixed &&
            open && (
              <button type="button" className="sh-add" title={`Open ${piece}`} onClick={open}>
                Open
              </button>
            )
          }
        />
      </ProblemField>
      {isOpen && (
        <Fixed isFixed={isFixed}>
          <div className="sh-piece-body">{children}</div>
        </Fixed>
      )}
    </div>
  );
}

// Rows that are only read: their boxes take nothing, and look so
function Fixed({ isFixed, children }: { isFixed: boolean; children: ReactNode }) {
  return isFixed ? (
    <fieldset className="recipe-fixed" disabled>
      {children}
    </fieldset>
  ) : (
    children
  );
}

// The options of each item of a section of the fit, in its order: of its
// piece, or in place (null: not read yet)
export function useItemOptions(
  project: string,
  setup: Options,
  section: Section,
): (Options | null)[] {
  const items = itemsOf(setup, section);
  const info = useProject(project).data;
  const pieces = useQueries({
    queries: items.map((item) => {
      const path = blockPath(project, info, section, item.piece ?? '');
      return {
        queryKey: keys.piece(path),
        enabled: item.piece !== null,
        queryFn: () => data(api.GET('/api/v1/pieces/{path}', { params: { path: { path } } })),
      };
    }),
  });
  return items.map(
    (item, i) => item.options ?? (isObject(pieces[i]?.data) ? (pieces[i].data as Options) : null),
  );
}

// Edits a fit as an observation or its first dataset comes into it (the
// observation by name, or its options in the fit): if the model of it can
// have values missing where the data have some, as the library says, the
// fit starts with what they count as (see withMissingResidual)
function useComing(project: string, draft: EditedBlock) {
  const describe = useDescribeObservation(project);
  return async (observation: string | Options, change: (setup: Options) => Options) => {
    // (of one that cannot be read: its problems are at its row)
    const missing = await describe.mutateAsync(observation).then(
      (described) => described.missing_values === true,
      () => false,
    );
    draft.edit((s) => (missing ? withMissingResidual(change(s)) : change(s)));
  };
}

// The entry of a menu that puts another block of the project in the place
// of one (none: there is no other)
function anotherOf(
  kind: string,
  all: string[],
  current: string | null,
  onChoose: (name: string) => void,
): MenuEntry[] {
  const others = all.filter((name) => name !== current);
  return others.length
    ? [
        {
          label: `Another ${kind}`,
          entries: others.map((name) => ({ label: name, onClick: () => onChoose(name) })),
        },
      ]
    : [];
}

// ---------------------------------------------------------------------------
// The datasets

// The datasets of the fit, each with its grid, and what it is compared
// with, which another observation takes (they swap); what adds one, to the
// first observation without one, puts another in its place, or takes it out
// (its observation then a model alone)
function DatasetsBlock({
  project,
  setup,
  draft,
  all,
  samplings,
  defs,
  isFixed,
}: BlockProps & { all: string[]; samplings: Sampling[] }) {
  const observations = itemsOf(setup, 'observations');
  const datasets = observations.map((_, i) => datasetOf(setup, i));
  const paired = datasets.map((_, i) => i).filter((i) => datasets[i] !== null);
  const free = datasets.indexOf(null);
  const labelOf = (i: number) => itemLabel(observations[i]);
  const coming = useComing(project, draft);
  const add = (i: number, dataset: string) => {
    const change = (s: Options) => withDataset(s, i, dataset);
    if (paired.length === 0)
      void coming(observations[i].piece ?? observations[i].options ?? {}, change);
    else draft.edit(change);
  };
  const entries =
    observations.length === 0
      ? nothingToAdd('Add an observation first')
      : free < 0
        ? nothingToAdd('Each observation has its dataset')
        : all.length === 0
          ? nothingToAdd('No datasets yet')
          : all.map((name) => ({
              label: name,
              description: observations.length > 1 ? `Compared with ${labelOf(free)}` : undefined,
              onClick: () => add(free, name),
            }));
  return (
    <ProblemField path={['datasets']} label="The datasets">
      <PieceBlock
        title="Datasets"
        isEmpty={paired.length === 0}
        add={!isFixed && <AddMenu label="Add a dataset" entries={entries} />}
      >
        {paired.map((i) => {
          const dataset = datasets[i];
          const piece = typeof dataset === 'string' && all.includes(dataset) ? dataset : null;
          const name = typeof dataset === 'string' ? dataset : IN_PLACE;
          return (
            <Piece
              key={i}
              folder="datasets"
              kind="dataset"
              name={name}
              piece={piece}
              type={samplings[i] ? gridText(samplings[i]) : ''}
              picture={
                <DatasetThumbnail
                  project={project}
                  dataset={typeof dataset === 'string' || isObject(dataset) ? dataset : null}
                  label={name}
                  size={MARK}
                />
              }
              path={['datasets', i]}
              isFixed={isFixed}
              menu={[
                ...anotherOf('dataset', all, piece, (other) =>
                  draft.edit((s) => withDataset(s, i, other)),
                ),
                { label: 'Remove', onClick: () => draft.edit((s) => withDataset(s, i, null)) },
              ]}
            >
              <DatasetKind project={project} dataset={dataset} defs={defs} />
              <Row
                title="Compared with"
                titleProps={{
                  title: 'The observation of the model that sees what it is compared with',
                }}
                box={
                  <ChoiceBox
                    label="The observation it is compared with"
                    text={labelOf(i)}
                    disabled={observations.length < 2}
                    entries={observations.map((_, j) => ({
                      label: labelOf(j),
                      description:
                        datasets[j] === null || j === i ? undefined : 'Gives its dataset in return',
                      current: j === i,
                      onClick: () => j !== i && draft.edit((s) => withDatasetsSwapped(s, i, j)),
                    }))}
                  />
                }
              />
            </Piece>
          );
        })}
      </PieceBlock>
    </ProblemField>
  );
}

// What a dataset is, as the library titles its type
function DatasetKind({
  project,
  dataset,
  defs,
}: {
  project: string;
  dataset: unknown;
  defs: Defs | undefined;
}) {
  const info = useProject(project).data;
  const piece = usePiece(
    typeof dataset === 'string' ? blockPath(project, info, 'datasets', dataset) : null,
  ).data;
  const options = typeof dataset === 'string' ? piece : dataset;
  return isObject(options) && typeof options.type === 'string' ? (
    <Fact title="Kind">{titled(defs, 'dataset', options.type).label}</Fact>
  ) : null;
}

// ---------------------------------------------------------------------------
// The galaxies and the lenses

// The galaxies (or the lenses) of the fit: each its piece (what it is in a
// few words, and where its values come from), under a name of the fit with
// several galaxies (or always, of a lens: its own name), which its menu
// renames; what adds one (naming the first, as the second comes), puts
// another piece in its place, or takes it out
function ItemsBlock({
  section,
  project,
  setup,
  draft,
  all,
  params,
  valued,
  galaxies,
  defs,
  isFixed,
}: BlockProps & {
  section: 'galaxies' | 'lenses';
  all: string[];
  params: SetupParam[];
  valued: Set<string>;
  galaxies: (Options | null)[];
}) {
  const items = itemsOf(setup, section);
  const lenses = useItemOptions(project, setup, 'lenses');
  const kind = section === 'galaxies' ? 'galaxy' : 'lens';
  // (the names of the items of the fit: each its own, as the library
  // wants of its galaxies, lenses and observations)
  const taken = (['galaxies', 'lenses', 'observations'] as const)
    .flatMap((s) => itemsOf(setup, s).map((item) => item.name))
    .filter((n): n is string => n !== null);
  const own = ownProperties(setup);
  const parametersOf = (name: string | null) =>
    params.filter((p) => p.item === (name ?? '')).map((p) => p.name);
  const onChange = (next: Item[]) => draft.edit((s) => withItems(s, section, next, valued));
  const add = (piece: string) => {
    if (section === 'galaxies' && items.length === 1 && items[0].name === null) {
      // (the first is named as the second comes: each needs a name)
      const first = freeName(items[0].piece ?? 'galaxy', taken);
      draft.edit((s) => {
        const named = withItemName(s, 'galaxies', 0, first, parametersOf(null), valued);
        return withItems(
          named,
          'galaxies',
          [
            ...itemsOf(named, 'galaxies'),
            { name: freeName(piece, [first, ...taken]), piece, options: null },
          ],
          valued,
        );
      });
      return;
    }
    const name = section === 'lenses' || items.length > 0 ? freeName(piece, taken) : null;
    onChange([...items, { name, piece, options: null }]);
  };
  // (what a galaxy is, its components; a lens, its pieces)
  const whatOf = (i: number) => {
    const options = section === 'galaxies' ? galaxies[i] : lenses[i];
    if (!options) return '';
    const [family, parts] =
      section === 'galaxies'
        ? ['component', componentsOf(options)]
        : ['lens_piece', piecesOf(options)];
    return parts
      .flatMap((part) =>
        typeof part.type === 'string' ? [inSentence(titled(defs, family, part.type).label)] : [],
      )
      .join(', ');
  };
  // (where the values of an item come from)
  const layered = layeredPieces(setup);
  const valuesOf = ({ piece, name }: Item) => {
    const ofFit = Object.keys(own).some((key) => parametersOf(name).includes(keyName(key)));
    if (piece === null || !valued.has(piece) || !layered.has(piece))
      return ofFit ? "This fit's own" : 'Its defaults';
    return ofFit ? `Of ${piece}, and this fit's own` : `Of ${piece}`;
  };
  return (
    <PieceBlock
      title={section === 'galaxies' ? 'Galaxies' : 'Lenses'}
      isEmpty={items.length === 0}
      add={
        !isFixed && (
          <AddMenu
            label={`Add a ${kind}`}
            entries={
              all.length
                ? all.map((name) => ({ label: name, onClick: () => add(name) }))
                : nothingToAdd(`No ${section} yet`)
            }
          />
        )
      }
    >
      {items.map((item, i) => {
        const label = itemLabel(item);
        return (
          <Piece
            key={item.name ?? item.piece ?? i}
            folder={section}
            kind={kind}
            name={label}
            piece={item.piece}
            type={whatOf(i)}
            picture={
              section === 'galaxies' ? (
                <GalaxyPicture
                  project={project}
                  item={item}
                  options={galaxies[i]}
                  valued={valued}
                  size={MARK}
                  label={label}
                />
              ) : undefined
            }
            path={[section, i]}
            isFixed={isFixed}
            onRename={
              item.name !== null
                ? (name) =>
                    draft.edit((s) =>
                      withItemName(s, section, i, name, parametersOf(item.name), valued),
                    )
                : undefined
            }
            taken={taken}
            menu={[
              ...anotherOf(kind, all, item.piece, (piece) =>
                onChange(items.map((it, j) => (j === i ? { ...it, piece } : it))),
              ),
              {
                label: 'Remove',
                onClick: () =>
                  draft.edit((s) => withoutItem(s, section, i, parametersOf(item.name), valued)),
              },
            ]}
          >
            {isRenamed(item) && (
              <Fact title={section === 'galaxies' ? 'Galaxy' : 'Lens'}>{item.piece}</Fact>
            )}
            <Fact title="Values">{valuesOf(item)}</Fact>
          </Piece>
        );
      })}
      {section === 'galaxies' && Array.isArray(setup.depth_order) && (
        <Fact
          title="In front first"
          about="The order of the galaxies along the line of sight (depth_order)"
        >
          {depthText(setup.depth_order)}
        </Fact>
      )}
    </PieceBlock>
  );
}

// ---------------------------------------------------------------------------
// The observations

// The observations of the fit: each its piece (its kind), under its name in
// the fit, if it has one, as its parameters are; and what it sees
// of the galaxies, the errors of its data, the noise of its mock data and
// its grid
function ObservationsBlock({
  project,
  setup,
  draft,
  all,
  valued,
  galaxies,
  samplings,
  errors,
  defs,
  isFixed,
}: BlockProps & {
  all: string[];
  valued: Set<string>;
  galaxies: (Options | null)[];
  samplings: Sampling[];
  errors: DataErrors[];
}) {
  const items = itemsOf(setup, 'observations');
  const observations = useItemOptions(project, setup, 'observations');
  const coming = useComing(project, draft);
  const seeable = seeableOf(setup, galaxies);
  const entries = all.length
    ? all.map((name) => ({
        label: name,
        onClick: () => void coming(name, (s) => withObservation(s, name, valued)),
      }))
    : nothingToAdd('No observations yet');
  return (
    <PieceBlock
      title="Observations"
      isEmpty={items.length === 0}
      add={!isFixed && <AddMenu label="Add an observation" entries={entries} />}
    >
      {items.map((item, i) => {
        const options = observations[i];
        const noise = options?.noise;
        return (
          <Piece
            key={`${item.name ?? item.piece} ${items.slice(0, i).filter((it) => it.piece === item.piece).length}`}
            folder="observations"
            kind="observation"
            name={itemLabel(item)}
            piece={item.piece}
            type={
              typeof options?.type === 'string'
                ? inSentence(titled(defs, 'observation', options.type).label)
                : ''
            }
            path={['observations', i]}
            catches={['seen', i]}
            isFixed={isFixed}
            menu={[
              ...anotherOf(
                'observation',
                all,
                item.piece,
                (piece) =>
                  void coming(piece, (s) =>
                    withItems(
                      s,
                      'observations',
                      items.map((it, j) => (j === i ? { ...it, piece } : it)),
                      valued,
                    ),
                  ),
              ),
              {
                label: 'Remove',
                onClick: () => draft.edit((s) => withoutObservation(s, i, valued)),
              },
            ]}
          >
            {isRenamed(item) && <Fact title="Observation">{item.piece}</Fact>}
            <ProblemField
              path={['seen', i]}
              catches={['seen']}
              label={`What observation ${i + 1} sees`}
            >
              <Row
                title="Sees"
                box={
                  <Choices
                    label="What the observation sees of the galaxies"
                    items={seeable}
                    value={seenOf(setup, i) ?? []}
                    all="everything"
                    onChange={(next) =>
                      draft.edit((s) => withSeen(s, i, next.length ? next : null))
                    }
                  />
                }
              />
            </ProblemField>
            {errors[i] && (
              <Fact
                title="Errors"
                about="The errors of its data, as the fit counts them: their noise"
              >
                {errorsText(errors[i])}
              </Fact>
            )}
            <Fact title="Noise" about="The noise of its mock data (its option noise)">
              {typeof noise === 'string'
                ? noise
                : isObject(noise)
                  ? `Its own, ${String(noise.type)}`
                  : 'None'}
            </Fact>
            {samplings[i] && (
              <Fact
                title="Grid"
                about="Its pixels and channels, as the fit makes them: those of its dataset, if it has one"
              >
                {gridText(samplings[i]) || 'Not known'}
              </Fact>
            )}
          </Piece>
        );
      })}
    </PieceBlock>
  );
}

// The likelihood of the observations: one for all, Gaussian while none is
// given (its type a choice, a new type keeping the options it shares with
// the old; its options rows under it), or likelihoods by observation, as
// the file gives them; the home of their problems
function LikelihoodBlock({ project, setup, draft, defs, isFixed }: BlockProps) {
  const { go } = useStudio();
  const likelihoods = setup.likelihoods;
  const own = isObject(likelihoods) && typeof likelihoods.type === 'string' ? likelihoods : null;
  const type = own ? String(own.type) : 'gauss';
  const member = memberOf(defs, 'likelihood', type);
  const optionKeys = Object.keys(propertiesOf(member)).filter((key) => key !== 'type');
  // (one with nothing but the Gaussian type: none, the default)
  const set = (next: Options) =>
    draft.edit((s) =>
      Object.keys(next).length === 1 && next.type === 'gauss'
        ? withoutKey(s, 'likelihoods')
        : { ...s, likelihoods: next },
    );
  return (
    <section className="sh-block">
      <ProblemField path={['likelihoods']} label="The likelihood">
        {isObject(likelihoods) && !own ? (
          <Row
            heading
            title="Likelihood"
            box={<span className="note">By observation, in the file</span>}
          />
        ) : (
          <>
            <Fixed isFixed={isFixed}>
              <Row
                heading
                title="Likelihood"
                box={
                  <ChoiceBox
                    label="The likelihood of the observations"
                    text={titleOf(defs, 'likelihood', type)}
                    faint={!own}
                    entries={typesOf(defs, 'likelihood').map((t) => ({
                      label: t.label,
                      description: t.description,
                      current: t.value === type,
                      onClick: () =>
                        t.value !== type && set(retyped(defs, 'likelihood', own ?? {}, t.value)),
                    }))}
                  />
                }
              />
            </Fixed>
            {defs && member && (
              <MoreRows
                id="likelihood-options"
                title="Its options"
                summary={countText(optionKeys.filter((key) => own?.[key] != null).length)}
              >
                <Fixed isFixed={isFixed}>
                  <OptionRows
                    ctx={{
                      defs,
                      project,
                      blocks: draft.blocks,
                      openBlock: (folder, name) => go({ kind: 'block', folder, name }),
                    }}
                    node={member}
                    keys={optionKeys}
                    value={own ?? { type }}
                    path={['likelihoods']}
                    onChange={set}
                  />
                </Fixed>
              </MoreRows>
            )}
          </>
        )}
      </ProblemField>
    </section>
  );
}

// The errors of the data of an observation in a few words, of each item
// (named, of several): its dataset's, or none, and then each value counts
// with an error of 1 in its unit (the library warns of it, at the
// dataset), unless the fit fits its noise
function errorsText(errors: NonNullable<DataErrors>): string {
  const text = (item: NonNullable<DataErrors>[number]) => {
    const unit = item.unit === null ? '' : ` ${unitText(item.unit)}`;
    if (item.given) return 'Of its dataset';
    return item.unit_noise ? `None: 1${unit} each` : 'None: its noise is fitted';
  };
  return errors.length === 1
    ? text(errors[0])
    : errors.map((item) => `${item.item}: ${inSentence(text(item))}`).join(', ');
}

// The pixels of a grid and their size, or the number of the regions of
// data in regions, and its channels, in a few words (e.g. "44 × 44 px of
// 8″, 40 × 12 km/s")
function gridText({ field, channels, nregions }: Sampling): string {
  const regions = nregions !== null && `${nregions} region${nregions === 1 ? '' : 's'}`;
  return [
    regions ||
      (field && `${field.pixels[0]} × ${field.pixels[1]} px of ${significant(field.step[0], 3)}″`),
    channels && `${channels.size} × ${significant(Math.abs(channels.step), 3)} km/s`,
  ]
    .filter(Boolean)
    .join(', ');
}

// What the observations of a fit can see, by name: of one galaxy, its
// named components; of several, the galaxies (whole) and their named
// components ('galaxy.component')
function seeableOf(setup: Options, galaxies: (Options | null)[]): string[] {
  const items = itemsOf(setup, 'galaxies');
  return items.flatMap((item, g) => {
    const options = galaxies[g];
    const components = (options ? componentsOf(options) : []).flatMap((c) =>
      typeof c.name === 'string' ? [c.name] : [],
    );
    const name = item.name ?? (typeof options?.name === 'string' ? options.name : null);
    if (items.length === 1) return components;
    return name === null ? [] : [name, ...components.map((c) => `${name}.${c}`)];
  });
}

// ---------------------------------------------------------------------------
// The fitter

// The fitter of the fit: chosen from a menu of the fitters of the project
// (shared by the fits that name them, see FitterScreen) and of the types
// of the library, by family. One written in the fit: its options, a row
// each; one of the project: its options in a few words, what opens it,
// and what makes a copy of it the fit's own.
function FitterBlock({
  project,
  setup,
  draft,
  defs,
}: {
  project: string;
  setup: Options;
  draft: EditedBlock;
  defs: Defs;
}) {
  const { go } = useStudio();
  const shared = draft.blocks.fitters ?? [];
  const kinds = useFitterKinds().data ?? [];
  const types = typesOf(defs, 'fitter');
  const fitter = setup.fitter;
  const named = typeof fitter === 'string' ? fitter : null;
  const own = isObject(fitter) ? fitter : null;
  const info = useProject(project).data;
  const shown = useFitterOptions(project, fitter);
  const choice = types.find((t) => t.value === shown?.type);
  const setFitter = (value: unknown) =>
    draft.edit((s) => (value === undefined ? withoutKey(s, 'fitter') : { ...s, fitter: value }));
  // (each fitter of the project by its type and the options it gives)
  const sharedPieces = useQueries({
    queries: shared.map((name) => {
      const file = blockPath(project, info, 'fitters', name);
      return {
        queryKey: keys.piece(file),
        queryFn: () => data(api.GET('/api/v1/pieces/{path}', { params: { path: { path: file } } })),
      };
    }),
  });
  const textOf = (options: Options) =>
    [
      types.find((t) => t.value === options.type)?.label ?? String(options.type ?? ''),
      fitterOptionsText(defs, options),
    ]
      .filter(Boolean)
      .join(', ');
  const entries: MenuEntry[] = [
    ...(shared.length
      ? [
          { section: 'Of the project' },
          ...shared.map((name, i) => {
            const options = sharedPieces[i]?.data;
            return {
              label: name,
              description: isObject(options) ? textOf(options) : undefined,
              current: name === named,
              onClick: () => setFitter(name),
            };
          }),
        ]
      : []),
    ...fitterTypeEntries(kinds, types, defs, own, setFitter),
  ];
  const ctx: RowsContext = {
    defs,
    project,
    blocks: draft.blocks,
    openBlock: (folder, name) => go({ kind: 'block', folder, name }),
  };
  return (
    <section className="sh-block">
      <ProblemField path={['fitter']} label="The fitter">
        <Row
          heading
          title="Fitter"
          box={
            <ChoiceBox
              label="The fitter"
              text={named ?? choice?.label ?? (fitter == null ? 'None' : String(own?.type ?? ''))}
              title={choice?.description}
              faint={fitter == null}
              width={368}
              search
              entries={entries}
            />
          }
        />
        {own && <FitterOptionRows ctx={ctx} options={own} path={['fitter']} onChange={setFitter} />}
      </ProblemField>
      {named && (
        <>
          <Fact title="Of the project">
            {shown ? textOf(shown) : shown === undefined ? 'Reading…' : `No fitter ${named}`}
          </Fact>
          <div className="recipe-acts">
            {shared.includes(named) && (
              <Button
                kind="small"
                onClick={() => go({ kind: 'block', folder: 'fitters', name: named })}
              >
                Open {named}
              </Button>
            )}
            {shown && (
              <Button
                kind="small"
                title="A copy of it in this fit, to change here alone"
                onClick={() => setFitter({ ...shown })}
              >
                Make it this fit's own
              </Button>
            )}
          </div>
        </>
      )}
    </section>
  );
}
