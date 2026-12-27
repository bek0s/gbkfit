// The sheet of a fit: what the next run fits, in two tabs, as the sheet of
// a galaxy has its model and its parameters. Its recipe, the datasets and
// the model apart, each with its mark (that of its rows on the board):
// first its datasets, what it is fitted to, each with a picture of itself
// and the observation of the model it is compared with (at its place in
// the section datasets); then its model: the galaxies (each with a
// picture of its light) and the lenses it puts in place, each a piece of
// the project (by a name in the fit when there are several: its
// parameters are then named after it), and its observations, how the
// model is seen (what each sees, the noise of its mock data, its grid),
// and their likelihood; its fitter, a fitter of the project (see
// FitterScreen) or one written in the fit, of a type and its options, a
// row each, and the bootstrap of its errors (see Bootstrap); and how many
// of its parameters a fit frees. Its parameters, a
// tab of their own (see FitParams): the list can be long. The words of the
// setups (of:, use:) stay in the file (see recipe.ts).
import { useQueries } from '@tanstack/react-query';
import { useCallback, useState } from 'react';
import { api, data, type SetupParamInfo } from '../../api/client';
import { blockPath, keys, useDescribeObservation, useFitterKinds, useProject, useSchema, type useSetupDescription } from '../../api/queries';
import { significant } from '../../components/format';
import { ProblemField, useProblemReveal } from '../../components/Problems';
import { unitText } from '../../components/units';
import { isObject, memberOf, propertiesOf, retyped, titled, typesOf, type Defs } from '../../components/schema';
import { Button } from '../../components/ui/basics';
import { Choice, Choices } from '../../components/ui/inputs';
import { DropMenu, type MenuEntry } from '../../components/ui/overlays';
import { PieceHead } from '../../components/ui/pieces';
import { Row } from '../../components/ui/rows';
import { useRemembered } from '../../components/remember';
import { useStudio } from '../../studio';
import { componentsOf } from '../galaxy/options';
import { OptionRows, type RowsContext } from '../../components/OptionRows';
import { BootstrapBlock } from './Bootstrap';
import { countsText, FitParams } from './FitParams';
import { DatasetKind, DatasetPicture, GalaxyPicture } from './pictures';
import type { EditedBlock } from '../editing';
import { FitterOptionRows, fitterOptionsText, fitterTypeEntries, useFitterOptions } from './fitter';
import { datasetOf, depthText, itemsOf, nameFor, ownProperties, seenOf, withDataset, withDatasetsSwapped, withItemName, withItems, withMissingResidual, withObservation, withoutItem, withoutKey, withoutObservation, withSeen, type Item, type Options, type Section } from './recipe';

// A parameter of the setup, as the server describes it (see SetupInfo):
// owner, the option of the setup that makes it (e.g. ['galaxies', 0,
// 'components', 1])
export type SetupParam = SetupParamInfo;

// The sampling of an observation of the fit as the library makes it (the
// data win: e.g. the grid of its data; see the server's SetupInfo)
type Sampling = NonNullable<ReturnType<typeof useSetupDescription>['data']>['observations'][number];

// The errors of the data of an observation of the fit, of each item, as
// the fit counts them (null: no data, or mock data; see the server's
// SetupInfo)
type DataErrors = NonNullable<ReturnType<typeof useSetupDescription>['data']>['errors'][number];

export function FitSheet({
  project,
  path,
  setup,
  draft,
  params,
  samplings,
  errors,
  described,
  derived,
  jointPriors,
}: {
  project: string;
  path: string;
  setup: Options;
  draft: EditedBlock;
  params: SetupParam[];
  // (of each observation, in its order)
  samplings: Sampling[];
  errors: DataErrors[];
  described: boolean;
  // (as the file of the fit has them: see FitParams)
  derived?: Record<string, string>;
  jointPriors?: Options[];
}) {
  const [tab, setTab] = useRemembered<'recipe' | 'params'>('fit-sheet-tab', 'recipe');
  // (a problem of one parameter is at its row, the others in the recipe)
  useProblemReveal(useCallback((at) => setTab(at[0] === 'params' && at.length > 2 ? 'params' : 'recipe'), [setTab]));
  const pieces = useProject(project).data?.pieces;
  const defs = (useSchema().data as { $defs?: Defs } | undefined)?.$defs;
  // (the pieces that have values, params/<piece>, by the Studio's
  // convention)
  const valued = new Set(pieces?.params ?? []);
  const galaxies = useItemOptions(project, setup, 'galaxies');
  return (
      <section className="gm-sheet fx-sheet" aria-label="The fit">
        <div className="gm-tabs" role="tablist">
          <button role="tab" aria-selected={tab === 'recipe'} onClick={() => setTab('recipe')}>
            Recipe
          </button>
          <button role="tab" aria-selected={tab === 'params'} onClick={() => setTab('params')}>
            Parameters <span>{params.length}</span>
          </button>
        </div>
        <div className="gm-scroll">
          {tab === 'recipe' ? (
            <div className="lp-sheet ob-sheet fx-recipe">
              <div className="fx-group" data-kind="dataset">
                <DatasetsBlock project={project} setup={setup} draft={draft} all={pieces?.datasets ?? []} samplings={samplings} defs={defs} />
              </div>
              <div className="fx-group" data-kind="model">
                <h3 className="fx-group-head">
                  <i className="fx-mark" data-kind="model" aria-hidden="true" />
                  Model <span className="sh-say">what is compared with them</span>
                </h3>
                <ItemsBlock section="galaxies" project={project} setup={setup} draft={draft} all={pieces?.galaxies ?? []} params={params} valued={valued} galaxies={galaxies} defs={defs} />
                <ItemsBlock section="lenses" project={project} setup={setup} draft={draft} all={pieces?.lenses ?? []} params={params} valued={valued} galaxies={galaxies} defs={defs} />
                <ObservationsBlock project={project} setup={setup} draft={draft} all={pieces?.observations ?? []} datasets={pieces?.datasets ?? []} valued={valued} galaxies={galaxies} samplings={samplings} errors={errors} defs={defs} />
              </div>
              {defs && <FitterBlock project={project} setup={setup} draft={draft} shared={pieces?.fitters ?? []} blocks={pieces ?? {}} defs={defs} />}
              {defs && <BootstrapBlock project={project} setup={setup} draft={draft} blocks={pieces ?? {}} defs={defs} />}
              <ParamsLine params={params} described={described} onShow={() => setTab('params')} />
            </div>
          ) : (
            <div className="fx-params-tab">
              <FitParams project={project} path={path} setup={setup} draft={draft} params={params} described={described} valued={valued} galaxies={galaxies} derived={derived} jointPriors={jointPriors} defs={defs} />
            </div>
          )}
        </div>
      </section>
  );
}

// The options of each item of a section of the fit, in its order: of its
// piece, or in place (null: not read yet)
export function useItemOptions(project: string, setup: Options, section: Section): (Options | null)[] {
  const items = itemsOf(setup, section);
  const info = useProject(project).data;
  const pieces = useQueries({
    queries: items.map((item) => {
      const path = blockPath(project, info, section, item.piece ?? '');
      return { queryKey: keys.piece(path), enabled: item.piece !== null, queryFn: () => data(api.GET('/api/v1/pieces/{path}', { params: { path: { path } } })) };
    }),
  });
  return items.map((item, i) => item.options ?? (isObject(pieces[i]?.data) ? (pieces[i].data as Options) : null));
}

// Edits a fit as an observation or its first dataset comes into it (the
// observation by name, or its options in the fit): if the model of it can
// have values missing where the data have some, as the library says, the
// fit starts with what they count as (see withMissingResidual)
function useComing(project: string, draft: EditedBlock) {
  const describe = useDescribeObservation(project);
  return async (observation: string | Options, change: (setup: Options) => Options) => {
    // (of one that cannot be read: its problems are at its row)
    const missing = await describe.mutateAsync(observation).then((described) => described.missing_values === true, () => false);
    draft.edit((s) => (missing ? withMissingResidual(change(s)) : change(s)));
  };
}

// ---------------------------------------------------------------------------
// The datasets

// The datasets of the fit, what it is fitted to: each with a picture of
// itself, what it is and its grid, and what it is compared with (the
// observation of the model at its place in the section datasets), which
// another observation takes (they swap); what adds one, to the first
// observation without one, puts another in its place, opens it, or takes
// it out (its observation then a model alone)
function DatasetsBlock({ project, setup, draft, all, samplings, defs }: { project: string; setup: Options; draft: EditedBlock; all: string[]; samplings: Sampling[]; defs: Defs | undefined }) {
  const { go } = useStudio();
  const observations = itemsOf(setup, 'observations');
  const kinds = useItemOptions(project, setup, 'observations');
  const paired = observations.map((_, i) => i).filter((i) => datasetOf(setup, i) !== null);
  const free = observations.findIndex((_, i) => datasetOf(setup, i) === null);
  const observationLabel = (i: number) => observations[i]?.piece ?? 'in place';
  const coming = useComing(project, draft);
  const add = (i: number, dataset: string) => {
    const change = (s: Options) => withDataset(s, i, dataset);
    if (paired.length === 0) void coming(observations[i].piece ?? observations[i].options ?? {}, change);
    else draft.edit(change);
  };
  return (
    <section className="sh-block" id="fx-datasets">
      <h3 className="fx-group-head">
        <i className="fx-mark" data-kind="dataset" aria-hidden="true" />
        Datasets <span className="sh-say">what the fit is fitted to{paired.length ? ` · ${paired.length}` : ''}</span>
      </h3>
      <ProblemField path={['datasets']} label="The datasets">
        {paired.length === 0 ? (
          <p className="sh-say">None yet: without a dataset, the fit has nothing to fit.</p>
        ) : (
          <div className="sh-pieces">
            {paired.map((i) => {
              const dataset = datasetOf(setup, i);
              const name = typeof dataset === 'string' ? dataset : 'written in the fit';
              const kind = kinds[i];
              const menu: MenuEntry[] = [
                ...(typeof dataset === 'string' && all.includes(dataset) ? [{ label: `Open ${dataset}`, onClick: () => go({ kind: 'block', folder: 'datasets', name: dataset }) }] : []),
                ...(all.length > 1 ? [{ label: 'Another dataset', entries: all.filter((n) => n !== dataset).map((n) => ({ label: n, onClick: () => draft.edit((s) => withDataset(s, i, n)) })) }] : []),
                { label: 'Take it out of the fit', onClick: () => draft.edit((s) => withDataset(s, i, null)) },
              ];
              return (
                <div key={i} className="fx-dataset">
                  <div className="fx-pictured">
                    <DatasetPicture project={project} dataset={dataset} label={name} />
                    <div className="sh-piece fx-piece">
                      <ProblemField path={['datasets', i]} label={`The dataset ${name}`}>
                        <PieceHead
                          kind="dataset"
                          name={name}
                          type={<DatasetKind project={project} dataset={dataset} defs={defs} />}
                          summary={samplings[i] ? gridSummary(samplings[i]) : ' '}
                          open={false}
                          foldable={false}
                          selected={false}
                          onFold={() => {}}
                          onSelect={() => typeof dataset === 'string' && all.includes(dataset) && go({ kind: 'block', folder: 'datasets', name: dataset })}
                          menu={menu}
                          menuTitle={`The dataset ${name}`}
                        />
                      </ProblemField>
                    </div>
                  </div>
                  <div className="fx-versus">
                    <span>compared with</span>
                    <DropMenu
                      label="The observation it is compared with"
                      entries={observations.map((_, j) => ({
                        label: observationLabel(j),
                        description: datasetOf(setup, j) === null || j === i ? undefined : `gives its dataset in return`,
                        current: j === i,
                        onClick: () => j !== i && draft.edit((s) => withDatasetsSwapped(s, i, j)),
                      }))}
                      target={
                        <button type="button" className="fx-versus-pick" title="Another observation of the model takes it">
                          <i className="fx-mark" data-kind="model" aria-hidden="true" />
                          {observationLabel(i)}
                          <span className="sh-say">{kind && typeof kind.type === 'string' ? ` · ${titled(defs, 'observation', kind.type).label.toLowerCase()}` : ''}</span>
                        </button>
                      }
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </ProblemField>
      <DropMenu
        label="Add a dataset"
        search={all.length > 8}
        entries={
          free < 0
            ? [{ label: observations.length ? 'Each observation has its dataset: add an observation (Model) first' : 'Add an observation (Model) first: a dataset is compared with one', onClick: () => {}, disabled: true }]
            : all.length
              ? all.map((name) => ({ label: name, description: `compared with ${observationLabel(free)}`, onClick: () => add(free, name) }))
              : [{ label: 'The project has no dataset yet', onClick: () => {}, disabled: true }]
        }
        target={
          <button type="button" className="ob-add" title="A dataset to fit, compared with the first observation without one">
            + Add a dataset
          </button>
        }
      />
    </section>
  );
}

// ---------------------------------------------------------------------------
// The galaxies and the lenses

// The galaxies (or the lenses) of the fit: each its piece (what it is in a
// few words, and where its values come from), under a name of the fit with
// several galaxies (or always, of a lens: its own name), which its menu
// renames; what adds one (naming the first, as the second comes), puts
// another piece in its place, opens it or takes it out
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
}: {
  section: 'galaxies' | 'lenses';
  project: string;
  setup: Options;
  draft: EditedBlock;
  all: string[];
  params: SetupParam[];
  valued: Set<string>;
  galaxies: (Options | null)[];
  defs: Defs | undefined;
}) {
  const { go } = useStudio();
  const items = itemsOf(setup, section);
  const lenses = useItemOptions(project, setup, 'lenses');
  const kind = section === 'galaxies' ? 'galaxy' : 'lens';
  // (the names of the items of the fit: each its own, as the library
  // wants of its galaxies, lenses and observations)
  const taken = (['galaxies', 'lenses', 'observations'] as const).flatMap((s) => itemsOf(setup, s).map((item) => item.name)).filter((n): n is string => n !== null);
  const own = ownProperties(setup);
  const parametersOf = (name: string | null) => params.filter((p) => p.item === (name ?? '')).map((p) => p.name);
  const onChange = (next: Item[]) => draft.edit((s) => withItems(s, section, next, valued));
  const add = (piece: string) => {
    if (section === 'galaxies' && items.length === 1 && items[0].name === null) {
      // (the first is named as the second comes: each needs a name)
      const first = nameFor(items[0].piece ?? 'galaxy', taken);
      draft.edit((s) => {
        const named = withItemName(s, 'galaxies', 0, first, parametersOf(null), valued);
        return withItems(named, 'galaxies', [...itemsOf(named, 'galaxies'), { name: nameFor(piece, [first, ...taken]), piece, options: null }], valued);
      });
      return;
    }
    const name = section === 'lenses' || items.length > 0 ? nameFor(piece, taken) : null;
    onChange([...items, { name, piece, options: null }]);
  };
  // (what a galaxy is, its components; a lens, its pieces)
  const whatOf = (i: number) => {
    const options = section === 'galaxies' ? galaxies[i] : lenses[i];
    if (!options) return '';
    if (section === 'galaxies') return componentsOf(options).map((c) => titled(defs, 'component', String(c.type)).label.toLowerCase()).join(' + ');
    const listed = Array.isArray(options.pieces) ? options.pieces : [];
    return listed.map((p) => (isObject(p) && typeof p.type === 'string' ? titled(defs, 'lens', p.type).label.toLowerCase() : '')).filter(Boolean).join(' + ');
  };
  const valuesOf = (item: Item) => {
    if (item.piece === null) return 'written in the fit';
    const ownCount = Object.keys(own).filter((key) => parametersOf(item.name).includes(key.split('[', 1)[0].trim())).length;
    if (!valued.has(item.piece)) return ownCount ? "this fit's own values" : `no values yet: open and save the ${kind}`;
    const values = `its values: params/${item.piece}`;
    return ownCount ? `${values}, with this fit's own` : values;
  };
  return (
    <section className="sh-block" id={`fx-${section}`}>
      <h3 className="sh-head">
        {section === 'galaxies' ? 'Galaxies' : 'Lenses'} <span className="sh-say">{items.length || 'none'}</span>
      </h3>
      {items.length > 0 && (
        <div className="sh-pieces">
          {items.map((item, i) => {
            const label = item.name ?? item.piece ?? 'in place';
            const menu: MenuEntry[] = [
              ...(item.piece !== null ? [{ label: `Open ${item.piece}`, onClick: () => go({ kind: 'block', folder: section, name: item.piece! }) }] : []),
              ...(all.length > 1 ? [{ label: `Another ${kind}`, entries: all.filter((n) => n !== item.piece).map((n) => ({ label: n, onClick: () => onChange(items.map((it, j) => (j === i ? { ...it, piece: n } : it))) })) }] : []),
              { label: 'Take it out of the fit', onClick: () => draft.edit((s) => withoutItem(s, section, i, parametersOf(item.name), valued)) },
            ];
            const head = (
              <div className="sh-piece fx-piece">
                <ProblemField path={[section, i]} label={`The ${kind} ${label}`}>
                  <PieceHead
                    kind={kind}
                    name={label}
                    type={whatOf(i) && <span className="fx-what">{whatOf(i)}</span>}
                    summary={item.name !== null && item.piece !== null && item.name !== item.piece ? `uses ${item.piece} · ${valuesOf(item)}` : valuesOf(item)}
                    open={false}
                    foldable={false}
                    selected={false}
                    onFold={() => {}}
                    onSelect={() => item.piece !== null && go({ kind: 'block', folder: section, name: item.piece })}
                    onRename={item.name !== null ? (name) => !taken.includes(name) && draft.edit((s) => withItemName(s, section, i, name, parametersOf(item.name), valued)) : undefined}
                    menu={menu}
                    menuTitle={`The ${kind} ${label}`}
                  />
                </ProblemField>
              </div>
            );
            // (a galaxy with a picture of its light)
            return section === 'galaxies' ? (
              <div key={i} className="fx-pictured">
                <GalaxyPicture project={project} item={item} options={galaxies[i]} valued={valued} label={label} />
                {head}
              </div>
            ) : (
              <div key={i}>{head}</div>
            );
          })}
        </div>
      )}
      <DropMenu
        label={`Add a ${kind}`}
        search={all.length > 8}
        entries={all.length ? all.map((name) => ({ label: name, onClick: () => add(name) })) : [{ label: `The project has no ${kind} yet`, onClick: () => {}, disabled: true }]}
        target={
          <button type="button" className="ob-add" title={section === 'galaxies' ? 'With two or more, each gets a name in the fit, and its parameters are named after it' : 'A lens bends the light of the galaxies behind it'}>
            + Add a {kind}
          </button>
        }
      />
      {section === 'galaxies' && Array.isArray(setup.depth_order) && (
        <p className="sh-say">
          In front first: <code>{depthText(setup.depth_order)}</code>
        </p>
      )}
    </section>
  );
}

// ---------------------------------------------------------------------------
// The observations

// The observations of the fit: each its piece (its kind, its data and what
// it sees in a few words), unfolded to its data first (a dataset of the
// project, or none: a model alone), what it sees of the galaxies, the
// errors of its data and the noise of its mock data; an observation added
// unfolds, to its data; and their likelihood (one for all)
function ObservationsBlock({
  project,
  setup,
  draft,
  all,
  datasets,
  valued,
  galaxies,
  samplings,
  errors,
  defs,
}: {
  project: string;
  setup: Options;
  draft: EditedBlock;
  all: string[];
  datasets: string[];
  valued: Set<string>;
  galaxies: (Options | null)[];
  samplings: Sampling[];
  errors: DataErrors[];
  defs: Defs | undefined;
}) {
  const { go } = useStudio();
  const items = itemsOf(setup, 'observations');
  const observations = useItemOptions(project, setup, 'observations');
  const coming = useComing(project, draft);
  const seeable = seeableOf(setup, galaxies);
  // (the observations unfolded, by index; the first at first)
  const [open, setOpen] = useState<Set<number>>(() => new Set([0]));
  const fold = (i: number) => setOpen((o) => (o.has(i) ? new Set([...o].filter((j) => j !== i)) : new Set([...o, i])));
  return (
    <section className="sh-block" id="fx-observations">
      <h3 className="sh-head">
        Observations <span className="sh-say">{items.length > 1 ? `${items.length} · a joint fit` : items.length || 'none'}</span>
      </h3>
      {items.length > 0 && (
        <div className="sh-pieces">
          {items.map((item, i) => {
            const options = observations[i];
            const dataset = datasetOf(setup, i);
            const names = seenOf(setup, i);
            const noise = options?.noise;
            const label = item.piece ?? 'in place';
            const kindTitle = options && typeof options.type === 'string' ? titled(defs, 'observation', options.type).label.toLowerCase() : '';
            const dataText = typeof dataset === 'string' ? `of ${dataset}` : isObject(dataset) ? 'of a dataset written in the fit' : 'no dataset: a model alone';
            const menu: MenuEntry[] = [
              ...(item.piece !== null ? [{ label: `Open ${item.piece}`, onClick: () => go({ kind: 'block', folder: 'observations', name: item.piece! }) }] : []),
              ...(typeof dataset === 'string' && datasets.includes(dataset) ? [{ label: `Open ${dataset}`, onClick: () => go({ kind: 'block', folder: 'datasets', name: dataset }) }] : []),
              ...(all.length > 1 ? [{ label: 'Another observation', entries: all.filter((n) => n !== item.piece).map((n) => ({ label: n, onClick: () => void coming(n, (s) => withItems(s, 'observations', items.map((it, j) => (j === i ? { ...it, piece: n } : it)), valued)) })) }] : []),
              { label: 'Take it out of the fit', onClick: () => draft.edit((s) => withoutObservation(s, i, valued)) },
            ];
            return (
              <div key={i} className="sh-piece ob-piece fx-piece" data-open={open.has(i) || undefined}>
                <ProblemField path={['observations', i]} label={`The observation ${label}`}>
                  <PieceHead
                    kind="observation"
                    name={label}
                    type={kindTitle && <span className="fx-what">{kindTitle}</span>}
                    summary={`${dataText} · sees ${names ? names.join(', ') : 'everything'}`}
                    open={open.has(i)}
                    selected={false}
                    onFold={() => fold(i)}
                    onSelect={() => fold(i)}
                    menu={menu}
                    menuTitle={`The observation ${label}`}
                  />
                </ProblemField>
                {open.has(i) && (
                  <div className="sh-piece-body">
                    <ProblemField path={['seen', i]} catches={['seen']} label={`What observation ${i + 1} sees`}>
                      <Row
                        title="Sees"
                        wideBox
                        box={<Choices label="What the observation sees of the galaxies" items={seeable} value={names ?? []} all="everything" onChange={(next) => draft.edit((s) => withSeen(s, i, next.length ? next : null))} />}
                      />
                    </ProblemField>
                    {errors[i] && (
                      <Row
                        title="Errors"
                        titleProps={{ title: 'The errors of its data, as the fit counts them: their noise' }}
                        wideBox
                        box={<span className="sh-num ob-ro fx-ro" title={errorsText(errors[i])}>{errorsText(errors[i])}</span>}
                      />
                    )}
                    <Row
                      title="Noise"
                      titleProps={{ title: 'The noise of its mock data (its option noise)' }}
                      wideBox
                      box={<span className="sh-num ob-ro fx-ro">{typeof noise === 'string' ? `${noise}, for mock data` : isObject(noise) ? `${String(noise.type)}, its own, for mock data` : 'none: no mock data'}</span>}
                    />
                    {samplings[i] && (
                      <Row
                        title="Grid"
                        titleProps={{ title: 'Its pixels and channels, as the fit makes them: those of its dataset, if it has one' }}
                        wideBox
                        box={<span className="sh-num ob-ro fx-ro" title={gridText(samplings[i], dataset !== null)}>{gridText(samplings[i], dataset !== null)}</span>}
                      />
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
      <DropMenu
        label="Add an observation"
        search={all.length > 8}
        entries={
          all.length
            ? all.map((name) => ({
                label: name,
                onClick: () => {
                  // (unfolded, to its data)
                  setOpen((o) => new Set([...o, items.length]));
                  void coming(name, (s) => withObservation(s, name, valued));
                },
              }))
            : [{ label: 'The project has no observation yet', onClick: () => {}, disabled: true }]
        }
        target={
          <button type="button" className="ob-add" title="Another observation of the galaxies: a joint fit">
            + Add an observation
          </button>
        }
      />
      {items.length > 0 && (
        <div className="sh-rows">
          <LikelihoodRows project={project} setup={setup} draft={draft} defs={defs} />
        </div>
      )}
    </section>
  );
}

// The likelihood of the observations: one for all, Gaussian while none
// is given (its type a choice, a new type keeping the options it shares
// with the old; its options rows under it), or likelihoods by
// observation, as the file gives them; the home of their problems
function LikelihoodRows({ project, setup, draft, defs }: { project: string; setup: Options; draft: EditedBlock; defs: Defs | undefined }) {
  const { go } = useStudio();
  const blocks = useProject(project).data?.pieces ?? {};
  const likelihoods = setup.likelihoods;
  const own = isObject(likelihoods) && typeof likelihoods.type === 'string' ? likelihoods : null;
  const type = own ? String(own.type) : 'gauss';
  const member = memberOf(defs, 'likelihood', type);
  // (one with nothing but the Gaussian type: none, the default)
  const set = (next: Options) => draft.edit((s) => (Object.keys(next).length === 1 && next.type === 'gauss' ? withoutKey(s, 'likelihoods') : { ...s, likelihoods: next }));
  return (
    <ProblemField path={['likelihoods']} label="The likelihood">
      {isObject(likelihoods) && !own ? (
        <Row title="Likelihood" wideBox box={<span className="sh-num ob-ro fx-ro">by observation, in the file</span>} />
      ) : (
        <>
          <Row title="Likelihood" wideBox box={<Choice label="The likelihood of the observations" value={type} onChange={(next) => set(retyped(defs, 'likelihood', own ?? {}, next))} items={typesOf(defs, 'likelihood')} />} />
          {defs && member && (
            <OptionRows
              ctx={{ defs, project, blocks, openBlock: (folder, name) => go({ kind: 'block', folder, name }) }}
              node={member}
              keys={Object.keys(propertiesOf(member)).filter((key) => key !== 'type')}
              value={own ?? { type }}
              path={['likelihoods']}
              onChange={set}
            />
          )}
        </>
      )}
    </ProblemField>
  );
}

// The errors of the data of an observation in a few words, of each item
// (named, of several): its dataset's, or none, and then each value counts
// with an error of 1 in its unit (the library warns of it, at the
// dataset), unless the fit fits its noise (e.g. "none (an error of 1
// Jy/beam each)", "moment0: none (an error of 1 each) · moment1: its
// dataset's")
function errorsText(errors: NonNullable<DataErrors>): string {
  const text = (item: NonNullable<DataErrors>[number]) => {
    const unit = item.unit === null ? '' : ` ${unitText(item.unit)}`;
    if (item.given) return "its dataset's";
    return item.unit_noise ? `none (an error of 1${unit} each)` : 'none (its noise is fitted)';
  };
  return errors.length === 1 ? text(errors[0]) : errors.map((item) => `${item.item}: ${text(item)}`).join(' · ');
}

// The grid of an observation in a few words: whose it is (its data's, or
// its own), its pixels and their size, and its channels (e.g. "its
// data's: 44 × 44 px of 8″ · 40 channels of 12 km/s")
function gridText(sampling: Sampling, data: boolean): string {
  return `${data ? "its dataset's" : 'its own'}: ${gridSummary(sampling) || 'not known'}`;
}

// The pixels of a grid and their size, and its channels, in a few words
// (e.g. "44 × 44 px of 8″ · 40 channels of 12 km/s")
function gridSummary(sampling: Sampling): string {
  const parts: string[] = [];
  const field = sampling.field;
  if (field) parts.push(`${field.pixels[0]} × ${field.pixels[1]} px of ${significant(field.step[0], 3)}″`);
  const channels = sampling.channels;
  if (channels) parts.push(`${channels.size} channels of ${significant(Math.abs(channels.step), 3)} km/s`);
  return parts.join(' · ');
}

// What the observations of a fit can see, by name: of one galaxy, its
// named components; of several, the galaxies (whole) and their named
// components ('galaxy.component')
function seeableOf(setup: Options, galaxies: (Options | null)[]): string[] {
  const items = itemsOf(setup, 'galaxies');
  return items.flatMap((item, g) => {
    const options = galaxies[g];
    const components = (options ? componentsOf(options) : []).flatMap((c) => (typeof c.name === 'string' ? [c.name] : []));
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
function FitterBlock({ project, setup, draft, shared, blocks, defs }: { project: string; setup: Options; draft: EditedBlock; shared: string[]; blocks: Record<string, string[]>; defs: Defs }) {
  const { go } = useStudio();
  const kinds = useFitterKinds().data ?? [];
  const types = typesOf(defs, 'fitter');
  const fitter = setup.fitter;
  const named = typeof fitter === 'string' ? fitter : null;
  const own = isObject(fitter) ? fitter : null;
  const info = useProject(project).data;
  const shown = useFitterOptions(project, fitter);
  const sharedFitter = named ? shown : null;
  const choice = types.find((t) => t.value === shown?.type);
  const family = kinds.find((k) => k.type === shown?.type)?.family_title;
  const setFitter = (value: unknown) => draft.edit((s) => (value === undefined ? withoutKey(s, 'fitter') : { ...s, fitter: value }));
  // (each fitter of the project by its type and the options it gives)
  const sharedPieces = useQueries({
    queries: shared.map((name) => {
      const file = blockPath(project, info, 'fitters', name);
      return { queryKey: keys.piece(file), queryFn: () => data(api.GET('/api/v1/pieces/{path}', { params: { path: { path: file } } })) };
    }),
  });
  const sharedText = (i: number) => {
    const options = sharedPieces[i]?.data;
    if (!isObject(options)) return undefined;
    const title = types.find((t) => t.value === options.type)?.label ?? String(options.type ?? '');
    const given = fitterOptionsText(defs, options);
    return given ? `${title} · ${given}` : title;
  };
  const entries: MenuEntry[] = [
    ...(shared.length ? [{ section: 'Of the project' } as MenuEntry, ...shared.map((name, i) => ({ label: name, description: sharedText(i), current: name === named, onClick: () => setFitter(name) }))] : []),
    ...fitterTypeEntries(kinds, types, defs, own, setFitter),
  ];
  const ctx: RowsContext = { defs, project, blocks, openBlock: (folder, name) => go({ kind: 'block', folder, name }) };
  return (
    <section className="sh-block" id="fx-fitter">
      <h3 className="sh-head">Fitter</h3>
      <ProblemField path={['fitter']} label="The fitter">
        <DropMenu
          label="The fitter"
          width={368}
          search
          entries={entries}
          target={
            // (the control of the kind of an observation, the same choice)
            <button type="button" className="ob-kind" title={choice?.description}>
              <span>
                <b>{named ?? choice?.label ?? (fitter == null ? 'Choose a fitter' : String(own?.type ?? ''))}</b>
                <small>{named ? `shared · ${choice?.label ?? '…'}` : own ? `written in this fit${family ? ` · ${family.toLowerCase()}` : ''}` : 'a fit needs one to run'}</small>
              </span>
            </button>
          }
        />
      </ProblemField>
      {own && (
        <div className="sh-rows">
          <FitterOptionRows ctx={ctx} options={own} path={['fitter']} onChange={setFitter} />
        </div>
      )}
      {named && (
        <>
          <p className="sh-say">{sharedFitter ? fitterOptionsText(defs, sharedFitter) || 'its defaults' : sharedFitter === undefined ? 'Reading it…' : `The project has no fitter ${named}`}</p>
          <div className="fx-fitter-acts">
            {blocks.fitters?.includes(named) && (
              <Button kind="small" onClick={() => go({ kind: 'block', folder: 'fitters', name: named })}>
                Open {named}
              </Button>
            )}
            {sharedFitter && (
              <Button kind="small" title="A copy of it in this fit, to change here alone" onClick={() => setFitter({ ...sharedFitter })}>
                Make it this fit's own
              </Button>
            )}
          </div>
        </>
      )}
    </section>
  );
}

// ---------------------------------------------------------------------------
// The parameters

// How many parameters the fit frees, fixes and ties, and what shows them
// (the tab of the parameters)
function ParamsLine({ params, described, onShow }: { params: SetupParam[]; described: boolean; onShow: () => void }) {
  return (
    <ProblemField path={['params']} label="The parameters">
    <section className="sh-block" id="fx-params">
      <h3 className="sh-head">
        Parameters <span className="sh-say">{params.length ? countsText(params) : described ? 'none yet' : '…'}</span>
      </h3>
      <p className="sh-say">
        Their starts, ranges and what a fit frees:{' '}
        <button type="button" className="fx-link" onClick={onShow}>
          in Parameters
        </button>
      </p>
    </section>
    </ProblemField>
  );
}
