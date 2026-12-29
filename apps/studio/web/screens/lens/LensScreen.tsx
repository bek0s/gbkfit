// The screen of a lens of the project: a bending of the light of the
// galaxies behind it, at a redshift, made of pieces (e.g. an SIE and a
// shear, or the mass of a galaxy). Its sheet shows the path of the light
// (you, the lens, the source its quoted strengths are of) with both
// redshifts, and its pieces, a line each that unfolds into its options
// that are not parameters (e.g. the galaxy whose mass it is), a row each,
// its parameters (see ParamRow), whose values are those of the params
// block of the same name (by the names of the lens: e.g. sie_theta_e),
// saved with it, and its own source redshift, if it has one. A piece's eye
// hides it in the picture only. Its picture shows what the lens makes of a
// source behind it (see LensPicture), with handles of the piece selected,
// over a field fitted to the lens as the screen opens (or fitted again, or
// zoomed), kept as it is edited.
import { useDebouncedValue } from '@mantine/hooks';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { pieceName, piecesOf } from '@/entities/lens/pieces';
import {
  formsOf,
  membersOf,
  propertiesOf,
  titleOf,
  typeOf,
  typesOf,
  withKey,
  type Defs,
  type Options,
} from '@/entities/library/schema';
import { naturalSpan, settingOf, withValues } from '@/entities/parameter/params';
import { useProjectPath } from '@/entities/project/place';
import { useProject } from '@/entities/project/queries';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { OptionsContext, useOptionsScope } from '@/features/options/context';
import { OptionRows } from '@/features/options/OptionRows';
import { ParamRow } from '@/features/parameters/ParamRow';
import type { LensParamInfo } from '@/shared/api/contract';
import { useLensDescription, useLensView, type LensFrame } from '@/shared/api/queries';
import { fmt, inSentence, significant } from '@/shared/lib/format';
import { hasError, type Problem } from '@/shared/lib/problems';
import { nextField } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { useLast } from '@/shared/lib/useLast';
import { settled, snap } from '@/shared/lib/values';
import { EyeButton } from '@/shared/ui/button/EyeButton';
import { IconButton } from '@/shared/ui/button/IconButton';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { useScrub } from '@/shared/ui/field/useScrub';
import { AddMenu } from '@/shared/ui/sheet/AddMenu';
import { SheetBlock, SheetHead } from '@/shared/ui/sheet/SheetBlock';
import { FoldAll } from '@/shared/ui/sheet/FoldAll';
import { Piece, PieceBody, pieceColour, PieceHead, Pieces } from '@/shared/ui/sheet/Piece';
import { Row, Rows } from '@/shared/ui/sheet/Row';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { Failure, Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { bareView, LensPicture, type PictureNote, type Source } from './LensPicture';
import { LightPath } from './LightPath';
import { useLensDraft, type LensDraft } from './useLensDraft';

// What the screen shows of the pieces, by their names (not saved; kept as
// pieces are added, removed or renamed, and through undo): those unfolded
// (null: the first, as the screen opens), those hidden in the picture,
// and the one selected (its handles in the picture)
interface PiecesView {
  open: Set<string> | null;
  hidden: Set<string>;
  selected: string | null;
}

export function LensScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const draft = useLensDraft(project, name);
  const head = useBlockHead(project, 'lenses', name);
  const options = draft.value?.options;
  const properties = useMemo(() => draft.value?.properties ?? {}, [draft.value]);
  const pieces = piecesOf(options ?? {});
  const description = useLensDescription(project, options);
  // (the description of the options as they are: none while it comes; its
  // problems, or those of the options before, while it comes)
  const current = description.data && !description.isPlaceholderData ? description.data : undefined;
  const problems = useMemo(() => description.data?.problems ?? [], [description.data]);
  // (whether the lens cannot be made: of warnings alone, it is)
  const failing = hasError(problems);
  // (each at its field, see ProblemsProvider; a failure to describe the
  // lens, one more)
  const shownProblems = useMemo<Problem[]>(
    () => [
      ...problems,
      ...(description.error
        ? [
            {
              severity: 'error' as const,
              path: [],
              message: description.error.message,
            },
          ]
        : []),
    ],
    [problems, description.error],
  );
  // (the parameters of each piece: of the last description of no error,
  // so that the rows stay while the next comes and while the lens has an
  // error; see paramsByPiece)
  const sound = useLast(current && !hasError(current.problems) ? current : undefined);
  const byPiece = useMemo(() => paramsByPiece(pieces, sound), [pieces, sound]);
  const params = useMemo(() => [...byPiece.values()].flat(), [byPiece]);
  const [ui, setUi] = useState<PiecesView>({ open: null, hidden: new Set(), selected: null });
  // (of the picture's Esc, which listens once)
  const clearPick = useCallback(() => setUi((u) => ({ ...u, selected: null })), []);
  const [source, setSource] = useState<Source>({ x: 0.1, y: 0.05, size: 0.1 });
  // (the field of the picture: null until the server fits one to the lens)
  const [frame, setFrame] = useState<LensFrame | null>(null);
  // (whether no piece is shown, none yet or every one hidden: the picture
  // shows the source as it is, of no call to the server)
  const bare =
    pieces.length === 0 || (!failing && pieces.every((p) => ui.hidden.has(pieceName(p))));
  // (what the picture is of: the lens as it is described, its hidden
  // pieces left out by the server (the lens still the whole of it), at the
  // values of the properties of its parameters, or their defaults; asked
  // for once they stand a moment, not at each step of a drag)
  const shown = useMemo(() => {
    if (!current || hasError(current.problems) || bare) return null;
    const described = current.parameters;
    const values = Object.fromEntries(
      described.map((p) => [
        p.name,
        properties[p.name] !== undefined ? properties[p.name] : p.default,
      ]),
    );
    const hidden = piecesOf(current.of).flatMap((p, i) => (ui.hidden.has(pieceName(p)) ? [i] : []));
    return { lens: current.of, values, hidden };
  }, [current, bare, properties, ui.hidden]);
  const [asked] = useDebouncedValue(shown, 80);
  const view = useLensView(project, asked?.lens, asked?.values ?? {}, frame, asked?.hidden ?? []);
  // (what the picture draws: the view of what is shown, else the last it
  // drew, while the next comes or while the lens cannot be drawn; and a
  // note of why, if it is not the lens as it is)
  const bareShown = useMemo(() => (bare ? bareView(frame) : undefined), [bare, frame]);
  const drawn = useLast(bareShown ?? (asked && !view.isError ? view.data : undefined));
  const note: PictureNote | null =
    pieces.length === 0
      ? { text: 'No pieces: the source as it is', bad: false }
      : failing
        ? { text: 'The lens has an error', bad: true }
        : view.isError && !bare
          ? { text: view.error.message, bad: true }
          : bare
            ? { text: 'Every piece hidden: the source as it is', bad: false }
            : drawn && drawn.left_out.length > 0
              ? {
                  text: `Not drawn: ${drawn.left_out.join(', ')}, the mass of a galaxy`,
                  bad: false,
                }
              : null;
  // (the field fitted, kept; the test source brought into its source
  // plane, if it is out of it)
  const fitted = frame === null && view.data ? view.data : null;
  useEffect(() => {
    if (!fitted) return;
    const { half, centre } = fitted;
    setFrame({ half, centre: [centre[0], centre[1]] });
    setSource((s) =>
      Math.abs(s.x - centre[0]) < half / 2 && Math.abs(s.y - centre[1]) < half / 2
        ? s
        : { ...s, x: centre[0] + half / 30, y: centre[1] + half / 60 },
    );
  }, [fitted]);
  // (how far the picture reaches from the origin, the span of the slider
  // of a position)
  const field = frame
    ? frame.half + Math.max(Math.abs(frame.centre[0]), Math.abs(frame.centre[1]))
    : 3;
  const values = Object.fromEntries(params.map((p) => [p.name, numberOf(p, properties)]));
  const setProperty = (key: string, value: unknown) =>
    draft.edit((s) => ({ ...s, properties: withKey(s.properties, key, value) }));
  // (a value set by a handle, as by its row: rounded as a drag of its
  // slider is, settled)
  const setValue = (key: string, value: number) => {
    const param = params.find((p) => p.name === key);
    if (!param) return;
    const v = settled(snap(value, naturalSpan(param, value, field)), param);
    if (v === null) return;
    draft.edit((s) => ({
      ...s,
      properties: withKey(s.properties, key, withValues(s.properties[key], param, [v])),
    }));
  };
  const selected = ui.selected !== null && !ui.hidden.has(ui.selected) ? ui.selected : null;
  return (
    <ProblemsProvider problems={shownProblems}>
      <section className="screen">
        <ScreenHead title={head.title} saving={draft} menu={head.menu} />
        {draft.error && <Failure className="screen-error">{draft.error.message}</Failure>}
        {draft.error && !draft.isRead ? null : !draft.isRead || !options ? (
          <Note className="screen-error">Reading the lens…</Note>
        ) : (
          <SheetLayout
            sheet={
              <Sheet label="The lens">
                <LensBlock
                  draft={draft}
                  options={options}
                  viewSource={drawn?.source_redshift ?? null}
                />
                <PiecesBlock
                  draft={draft}
                  options={options}
                  pieces={pieces}
                  byPiece={byPiece}
                  properties={properties}
                  field={field}
                  ui={ui}
                  onUi={setUi}
                  onProperty={setProperty}
                />
              </Sheet>
            }
            picture={
              <LensPicture
                view={drawn}
                note={note}
                onZoom={(wider) => {
                  // (of the field kept, else of that drawn, e.g. of no piece)
                  const at =
                    frame ??
                    (drawn && {
                      half: drawn.half,
                      centre: [drawn.centre[0], drawn.centre[1]] as [number, number],
                    });
                  if (at) setFrame({ ...at, half: nextField(2 * at.half, wider) / 2 });
                }}
                onFit={() => setFrame(null)}
                source={source}
                onSource={setSource}
                selected={selected}
                handles={selected === null ? null : handlesOf(byPiece.get(selected), values)}
                dots={centresOf(pieces, byPiece, values, ui.hidden, selected)}
                onPick={(piece) =>
                  setUi((u) => ({
                    ...u,
                    selected: piece,
                    open: new Set([...(u.open ?? firstOpen(pieces)), piece]),
                  }))
                }
                onClearPick={clearPick}
                onHandle={setValue}
              />
            }
          />
        )}
      </section>
    </ProblemsProvider>
  );
}

// The lens itself: the path of the light, and its redshift and that of the
// source its quoted strengths are of (e.g. the Einstein radius of an SIE,
// as lens models quote it), of the pieces without one of their own; the
// path shows the source the picture is of (that of the lens, else of its
// first quoted piece: viewSource)
function LensBlock({
  draft,
  options,
  viewSource,
}: {
  draft: LensDraft;
  options: Options;
  viewSource: number | null;
}) {
  const set = (key: string, value: number | undefined) =>
    draft.edit((s) => ({ ...s, options: withKey(s.options, key, value) }));
  const z = typeof options.redshift === 'number' ? options.redshift : undefined;
  const zs = typeof options.source_redshift === 'number' ? options.source_redshift : undefined;
  // (any number: the library says which it cannot take, at its field)
  const setZ = (v: number) => set('redshift', v);
  const setZs = (v: number) => set('source_redshift', v);
  const scrubZ = useScrub(z, [0, 2], setZ);
  const scrubZs = useScrub(zs, [0, 4], setZs);
  return (
    <SheetBlock>
      {/* (the home of the problems of no other place) */}
      <ProblemField path={[]} label="Lens">
        <SheetHead>Light path</SheetHead>
      </ProblemField>
      <LightPath lens={z} source={zs ?? viewSource ?? undefined} />
      <Rows>
        <ProblemField path={['redshift']} label="Lens redshift">
          <Row
            label="Lens redshift"
            labelProps={scrubZ}
            control={
              <NumberInput
                value={z}
                label="The redshift of the lens"
                placeholder="needed"
                onChange={setZ}
                onClear={() => set('redshift', undefined)}
              />
            }
          />
        </ProblemField>
        <ProblemField path={['source_redshift']} label="Source redshift">
          <Row
            label="Source redshift"
            labelProps={{
              ...scrubZs,
              title:
                'The redshift of the source that the strengths of its pieces (e.g. an Einstein radius) are quoted for, but of those with their own\nDrag sideways to change it',
            }}
            control={
              <NumberInput
                value={zs}
                label="The source redshift of the lens"
                placeholder="none"
                onChange={setZs}
                onClear={() => set('source_redshift', undefined)}
              />
            }
          />
        </ProblemField>
      </Rows>
    </SheetBlock>
  );
}

// Its pieces: a line each, which a click selects (its handles in the
// picture; unfolded, if it was folded) or, if it is selected, selects no
// longer; its chevron folds or unfolds it, and only that; unfolded, its
// options, its parameters and its own source redshift; its menu renames
// it, shows it alone in the picture, duplicates it or removes it, the
// properties of its parameters with it (moved, copied or dropped, by the
// names the library gives them); what adds a piece of a type, and unfolds
// or folds them all
function PiecesBlock({
  draft,
  options,
  pieces,
  byPiece,
  properties,
  field,
  ui,
  onUi,
  onProperty,
}: {
  draft: LensDraft;
  options: Options;
  pieces: Options[];
  byPiece: Map<string, LensParamInfo[]>;
  properties: Options;
  field: number;
  ui: PiecesView;
  onUi: (change: (ui: PiecesView) => PiecesView) => void;
  onProperty: (key: string, value: unknown) => void;
}) {
  const defs = draft.defs;
  const types = typesOf(defs, 'lens_piece');
  const project = useProjectPath();
  const blocks = useProject(project).data?.names;
  const scope = defs && blocks ? { defs, blocks } : null;
  const names = pieces.map(pieceName);
  const open = ui.open ?? firstOpen(pieces);
  const freeName = (base: string, more: (k: number) => string) => {
    let name = base;
    for (let k = 2; names.includes(name); k++) name = more(k);
    return name;
  };
  // (what the screen shows of the pieces, with a name replaced, or gone)
  const renamed = (u: PiecesView, from: string, to: string | null): PiecesView => {
    const swap = (set: Set<string>) =>
      new Set([...set].flatMap((n) => (n !== from ? [n] : to === null ? [] : [to])));
    return {
      ...u,
      open: swap(u.open ?? firstOpen(pieces)),
      hidden: swap(u.hidden),
      selected: u.selected === from ? to : u.selected,
    };
  };
  const add = (type: string) => {
    const name = freeName(type, (k) => `${type}${k}`);
    draft.edit((s) => ({
      ...s,
      options: {
        ...s.options,
        pieces: [...piecesOf(s.options), name === type ? { type } : { type, name }],
      },
    }));
    onUi((u) => ({
      ...u,
      open: new Set([...(u.open ?? firstOpen(pieces)), name]),
      selected: name,
    }));
  };
  const rename = (from: string, to: string) => {
    if (!to || to === from || names.includes(to)) return;
    const moves = new Map((byPiece.get(from) ?? []).map((p) => [p.name, paramName(to, p.key)]));
    draft.edit((s) => ({
      options: {
        ...s.options,
        pieces: piecesOf(s.options).map((p) => (pieceName(p) === from ? { ...p, name: to } : p)),
      },
      properties: Object.fromEntries(
        Object.entries(s.properties).map(([key, value]) => [moves.get(key) ?? key, value]),
      ),
    }));
    onUi((u) => renamed(u, from, to));
  };
  const duplicate = (from: string) => {
    const copy = freeName(`${from}_copy`, (k) => `${from}_copy${k}`);
    const own = byPiece.get(from) ?? [];
    draft.edit((s) => {
      const list = piecesOf(s.options);
      const at = list.findIndex((p) => pieceName(p) === from);
      const copies = Object.fromEntries(
        own
          .filter((p) => s.properties[p.name] !== undefined)
          .map((p) => [paramName(copy, p.key), s.properties[p.name]]),
      );
      return {
        options: {
          ...s.options,
          pieces: [...list.slice(0, at + 1), { ...list[at], name: copy }, ...list.slice(at + 1)],
        },
        properties: { ...s.properties, ...copies },
      };
    });
    onUi((u) => ({
      ...u,
      open: new Set([...(u.open ?? firstOpen(pieces)), copy]),
      selected: copy,
    }));
  };
  // (a piece replaced, by its name)
  const setPiece = (name: string, next: Options) =>
    draft.edit((s) => ({
      ...s,
      options: {
        ...s.options,
        pieces: piecesOf(s.options).map((p) => (pieceName(p) === name ? next : p)),
      },
    }));
  const remove = (gone: string) => {
    const dropped = new Set((byPiece.get(gone) ?? []).map((p) => p.name));
    draft.edit((s) => ({
      options: { ...s.options, pieces: piecesOf(s.options).filter((p) => pieceName(p) !== gone) },
      properties: Object.fromEntries(
        Object.entries(s.properties).filter(([key]) => !dropped.has(key)),
      ),
    }));
    onUi((u) => renamed(u, gone, null));
  };
  const toggled = (set: Set<string>, name: string) =>
    set.has(name) ? new Set([...set].filter((n) => n !== name)) : new Set([...set, name]);
  // (whether a piece is alone in the picture: every other one hidden)
  const alone = (name: string) =>
    names.length > 1 && !ui.hidden.has(name) && names.every((n) => n === name || ui.hidden.has(n));
  const lensSource = typeof options.source_redshift === 'number' ? options.source_redshift : null;
  return (
    <OptionsContext value={scope}>
      <SheetBlock>
        <ProblemField path={['pieces']} label="Pieces">
          <SheetHead
            note={pieces.length}
            actions={
              <>
                <FoldAll
                  what="piece"
                  canUnfold={!names.every((n) => open.has(n))}
                  canFold={!names.every((n) => !open.has(n))}
                  onUnfold={() => onUi((u) => ({ ...u, open: new Set(names) }))}
                  onFold={() => onUi((u) => ({ ...u, open: new Set() }))}
                />
                <AddMenu
                  label="Add a piece"
                  entries={types.map((t) => ({
                    label: t.label,
                    description: t.description,
                    onClick: () => add(t.value),
                  }))}
                />
              </>
            }
          >
            Pieces
          </SheetHead>
        </ProblemField>
        {pieces.length === 0 && <Note small>No pieces yet</Note>}
        <Pieces>
          {pieces.map((piece, i) => {
            const name = names[i];
            const own = byPiece.get(name) ?? [];
            const isOpen = open.has(name);
            const isHidden = ui.hidden.has(name);
            const zs = typeof piece.source_redshift === 'number' ? piece.source_redshift : null;
            return (
              <Piece key={i} colour={pieceColour(i)}>
                <ProblemField path={['pieces', i]} label={name}>
                  <PieceHead
                    kind="piece"
                    name={name}
                    type={typeWords(defs, piece)}
                    about={valuesText(own, properties)}
                    badge={zs !== null && `source at z ${zText(zs)}`}
                    badgeTitle="Its own source redshift, not that of the lens"
                    open={isOpen}
                    selected={name === ui.selected}
                    hidden={isHidden}
                    onFold={() =>
                      onUi((u) => ({ ...u, open: toggled(u.open ?? firstOpen(pieces), name) }))
                    }
                    onSelect={() =>
                      // (selected, and unfolded; or, if it was, folded and
                      // selected no longer)
                      onUi((u) => {
                        const open = u.open ?? firstOpen(pieces);
                        return u.selected === name
                          ? {
                              ...u,
                              selected: null,
                              open: new Set([...open].filter((n) => n !== name)),
                            }
                          : { ...u, selected: name, open: new Set([...open, name]) };
                      })
                    }
                    onRename={(to) => rename(name, to)}
                    eye={
                      <EyeButton
                        what="the piece"
                        isHidden={isHidden}
                        onClick={() => onUi((u) => ({ ...u, hidden: toggled(u.hidden, name) }))}
                      />
                    }
                    menu={[
                      {
                        label: alone(name)
                          ? 'Show all in the picture'
                          : 'Show it alone in the picture',
                        onClick: () =>
                          onUi((u) => ({
                            ...u,
                            hidden: alone(name)
                              ? new Set()
                              : new Set(names.filter((n) => n !== name)),
                          })),
                      },
                      { label: 'Duplicate', onClick: () => duplicate(name) },
                      { label: 'Remove', onClick: () => remove(name) },
                    ]}
                    menuTitle="Rename, show alone, duplicate, remove"
                  />
                </ProblemField>
                {isOpen && (
                  <PieceBody>
                    {scope && (
                      <PieceOptions
                        piece={piece}
                        path={['pieces', i]}
                        needed
                        onChange={(next) => setPiece(name, next)}
                      />
                    )}
                    {piece.type === 'mass' && (
                      <Note small>Its parameters are those of its galaxy</Note>
                    )}
                    {own.map((p) => (
                      <ParamRow
                        key={p.name}
                        param={p}
                        title={p.title ?? p.key}
                        value={numberOf(p, properties)}
                        field={field}
                        onValue={(v) => onProperty(p.name, withValues(properties[p.name], p, [v]))}
                      />
                    ))}
                    {canBeQuoted(defs, String(piece.type)) && (
                      <SourceOption
                        own={zs}
                        lens={lensSource}
                        onChange={(v) => setPiece(name, withKey(piece, 'source_redshift', v))}
                      />
                    )}
                    {scope && (
                      <PieceOptions
                        piece={piece}
                        path={['pieces', i]}
                        needed={false}
                        onChange={(next) => setPiece(name, next)}
                      />
                    )}
                  </PieceBody>
                )}
              </Piece>
            );
          })}
        </Pieces>
      </SheetBlock>
    </OptionsContext>
  );
}

// The options of a piece that are not parameters, a row each as the
// library's schema has them: those it needs (e.g. the galaxy whose mass it
// is, the files of deflection maps), before its parameters; or the others
// (e.g. the orders of multipoles), after them. Its name (its line) and its
// source redshift (see SourceOption) are apart.
function PieceOptions({
  piece,
  path,
  needed,
  onChange,
}: {
  piece: Options;
  path: (string | number)[];
  needed: boolean;
  onChange: (piece: Options) => void;
}) {
  const ctx = useOptionsScope();
  const { form } = formsOf(ctx.defs, 'lens_piece', piece);
  if (!form) return null;
  const required = new Set(Array.isArray(form.required) ? form.required : []);
  const keys = Object.keys(propertiesOf(form)).filter(
    (key) => !APART.has(key) && required.has(key) === needed,
  );
  return <OptionRows node={form} keys={keys} value={piece} path={path} onChange={onChange} />;
}

// The options of a piece shown elsewhere than its rows of options
const APART = new Set(['type', 'name', 'source_redshift']);

// The source redshift of a piece: its own, or that of the lens (shown
// faint, until one is set); undefined: the lens's again
function SourceOption({
  own,
  lens,
  onChange,
}: {
  own: number | null;
  lens: number | null;
  onChange: (value: number | undefined) => void;
}) {
  return (
    <Row
      label="Source redshift"
      about="The redshift of the source its strength is quoted for: by default, that of the lens"
      control={
        <>
          <NumberInput
            value={own ?? undefined}
            label="The source redshift of the piece"
            placeholder={lens === null ? 'needed' : zText(lens)}
            valid={(v) => Number.isFinite(v) && v > 0}
            onChange={onChange}
            onClear={() => onChange(undefined)}
          />
          {own !== null && (
            <IconButton
              size="row"
              title={`Back to that of the lens${lens === null ? '' : `, ${zText(lens)}`}`}
              label="Back to the source redshift of the lens"
              onClick={() => onChange(undefined)}
            >
              ↺
            </IconButton>
          )}
        </>
      }
    />
  );
}

// The type of a piece in a few words (e.g. 'singular isothermal ellipsoid'),
// and the galaxy whose mass it is
function typeWords(defs: Defs | undefined, piece: Options): string {
  const type = inSentence(titleOf(defs, 'lens_piece', String(piece.type))).replace(
    / \([A-Z]+\)$/,
    '',
  );
  return piece.type === 'mass'
    ? `${type}, ${typeof piece.galaxy === 'string' ? piece.galaxy : 'none chosen'}`
    : type;
}

// The values of a piece, by the titles of its parameters
function valuesText(params: LensParamInfo[], properties: Options): string {
  return params
    .map((p) => `${p.title ?? p.key} ${fmt(numberOf(p, properties))}${unitText(p.unit)}`)
    .join(' · ');
}

// The value of a parameter of the lens (its default if it has none)
function numberOf(param: LensParamInfo, properties: Options): number {
  const setting = settingOf(properties, param);
  return ('values' in setting ? setting.values[0] : undefined) ?? param.default ?? 0;
}

// The handles of a piece in the picture: of a shape (its centre, and of an
// Einstein radius, its ellipse with its position angle and axis ratio) or
// of a shear (its strength and angle), by the keys of its parameters
function handlesOf(params: LensParamInfo[] | undefined, values: Record<string, number>) {
  if (!params) return null;
  const named = (key: string) => params.find((p) => p.key === key)?.name;
  const keys = {
    xpos: named('xpos'),
    ypos: named('ypos'),
    posa: named('posa'),
    q: named('q'),
    theta_e: named('theta_e'),
    gamma: named('gamma'),
  };
  if (keys.gamma && keys.posa) return { kind: 'shear' as const, keys, values };
  if (keys.xpos && keys.ypos) return { kind: 'shape' as const, keys, values };
  return null;
}

export type Handles = ReturnType<typeof handlesOf>;

// The centres of the pieces not selected nor hidden that have one, a dot
// each in the picture (a click selects its piece)
function centresOf(
  pieces: Options[],
  byPiece: Map<string, LensParamInfo[]>,
  values: Record<string, number>,
  hidden: Set<string>,
  selected: string | null,
) {
  return pieces.flatMap((piece, i) => {
    const name = pieceName(piece);
    if (name === selected || hidden.has(name)) return [];
    const own = byPiece.get(name) ?? [];
    const x = own.find((p) => p.key === 'xpos')?.name;
    const y = own.find((p) => p.key === 'ypos')?.name;
    return x && y ? [{ piece: name, x: values[x], y: values[y], colour: colourOf(i) }] : [];
  });
}

export type Dots = ReturnType<typeof centresOf>;

// The parameters of each piece, by its name, of a description of the lens
// (of its options as they are, or as they were before an edit while the
// description of the next comes): matched to the pieces by name, or by
// place for a piece renamed since; each named for its piece as it is
// (see paramName)
function paramsByPiece(
  pieces: Options[],
  described: { parameters: LensParamInfo[]; of: Options } | undefined,
): Map<string, LensParamInfo[]> {
  const before = piecesOf(described?.of ?? {}).map(pieceName);
  const now = pieces.map(pieceName);
  const all = described?.parameters ?? [];
  return new Map(
    pieces.map((piece, i) => {
      const name = pieceName(piece);
      const at = before.includes(name)
        ? before.indexOf(name)
        : i < before.length && !now.includes(before[i])
          ? i
          : -1;
      return [
        name,
        all.filter((p) => p.owner[1] === at).map((p) => ({ ...p, name: paramName(name, p.key) })),
      ];
    }),
  );
}

// The name of a parameter of a piece in its lens (as the library names
// them: <piece>_<key>, e.g. main_theta_e; see Lens.pdescs)
function paramName(piece: string, key: string): string {
  return `${piece}_${key}`;
}

// The pieces unfolded as the screen opens: the first
function firstOpen(pieces: Options[]): Set<string> {
  return new Set(pieces.slice(0, 1).map(pieceName));
}

// The colour of the piece at a place
function colourOf(i: number): string {
  return `var(--${pieceColour(i)})`;
}

// A redshift as written (to 6 digits)
function zText(z: number): string {
  return significant(z, 6);
}

// Whether a piece of a type can be quoted for a source: whether it has
// the option source_redshift (see the schema)
function canBeQuoted(defs: Defs | undefined, type: string): boolean {
  if (!defs) return false;
  const member = membersOf(defs.lens_piece ?? {}, defs).find((m) => typeOf(m) === type);
  return member !== undefined && 'source_redshift' in propertiesOf(member);
}
