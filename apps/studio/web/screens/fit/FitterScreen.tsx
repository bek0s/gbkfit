// The screen of a fitter, a block of the project (fitters/<name>) that fits
// name as their fitter (see the library's Fitter). Its sheet: its type, a
// menu of the fitters of the library by family (each with what it is),
// and its options, a row each, by the schema of its type (see OptionRows);
// and the fits that use it. Its picture: the fitters of the library side
// by side, as each declares itself (see the server's /fitters): what it is
// and gives, whether it evaluates points in batches, what the free
// elements of its fits take and what it needs; its own marked. Its
// problems, as the library finds them, are at their options. Its edits are
// written to its file when saved (also Ctrl+S).
import { useDebouncedValue } from '@mantine/hooks';
import { useFitterKinds, useFitterProblems, useReferences } from '../../api/queries';
import { ProblemCounter, ProblemField, ProblemsProvider, type Problem } from '../../components/Problems';
import { type Defs, type Options } from '../../components/SchemaForm';
import { DropMenu } from '../../components/ui/overlays';
import { SheetLayout } from '../../components/ui/sheet';
import { useBlockHead } from '../../shell/BlockMenu';
import { SaveControls, ScreenHead } from '../../shell/ScreenHead';
import { useStudio } from '../../studio';
import { useEditedBlock } from '../editing';
import { problemText } from '../galaxy/Model';
import { typesOf, type TypeChoice } from '../galaxy/schema';
import { type RowsContext } from '../observation/OptionRows';
import { FitterOptionRows, fitterOptionKeys, fitterTypeEntries, type FitterKind } from './fitter';

export function FitterScreen({ name }: { name: string }) {
  const { project, go } = useStudio();
  const root = project ?? '.';
  const edited = useEditedBlock(root, 'fitters', name);
  const head = useBlockHead(root, 'fitters', name);
  const options = edited.options;
  const defs = edited.defs;
  // (its problems, as its options settle)
  const [settled] = useDebouncedValue(options, 300);
  const described = useFitterProblems(root, settled);
  const problems: Problem[] = (described.data ?? []).map((p) => ({ ...p, message: problemText(p.message) }));
  const kinds = useFitterKinds().data ?? [];
  const types = typesOf(defs, 'fitter');
  const type = typeof options?.type === 'string' ? options.type : null;
  const title = types.find((t) => t.value === type)?.label;
  const ctx: RowsContext | null = defs ? { defs, project: root, blocks: edited.blocks, openBlock: (folder, block) => go({ kind: 'block', folder, name: block }) } : null;
  if (project === null) return null;
  return (
    <ProblemsProvider problems={problems}>
      <section className="screen ft-screen">
        <ScreenHead up="fit" tags={title ? [title] : []} title={head.title}>
          <ProblemCounter />
          <SaveControls saving={edited} />
          {head.menu}
        </ScreenHead>
        {edited.error && <p className="error screen-error">{edited.error.message}</p>}
        {!options || !ctx || !defs ? (
          <p className="note screen-error">Reading the fitter…</p>
        ) : (
          <SheetLayout
            className="ft-body"
            width={400}
            sheet={
              // (its options take the rows of the sheet of an observation)
              <aside className="lp-sheet ob-sheet ft-sheet" aria-label="The fitter">
                <TypeBlock options={options} types={types} kinds={kinds} defs={defs} onChange={edited.set} />
                <OptionsBlock ctx={ctx} options={options} onChange={edited.set} />
                <UsedByBlock path={edited.path} />
              </aside>
            }
            picture={<FitterKinds kinds={kinds} types={types} current={type} />}
          />
        )}
      </section>
    </ProblemsProvider>
  );
}

// Its type: a menu of the fitters of the library, by family, each with
// what it is; another keeps the options that it has too
function TypeBlock({ options, types, kinds, defs, onChange }: { options: Options; types: TypeChoice[]; kinds: FitterKind[]; defs: Defs; onChange: (options: Options) => void }) {
  const current = types.find((t) => t.value === options.type);
  const entries = fitterTypeEntries(kinds, types, defs, options, onChange);
  return (
    <section className="sh-block" id="ft-type">
      <h3 className="sh-head">Type</h3>
      <ProblemField path={[]} label="The fitter">
        <DropMenu
          label="Its type"
          width={368}
          search
          entries={entries}
          target={
            // (the control of the kind of an observation, the same choice)
            <button type="button" className="ob-kind" title={current?.description}>
              <span>
                <b>{current?.label ?? String(options.type ?? 'Choose its type')}</b>
                <small>{current?.description ?? ' '}</small>
              </span>
            </button>
          }
        />
      </ProblemField>
    </section>
  );
}

// Its options, a row each, in the order of the schema of its type
function OptionsBlock({ ctx, options, onChange }: { ctx: RowsContext; options: Options; onChange: (options: Options) => void }) {
  const keys = fitterOptionKeys(ctx.defs, options);
  if (keys.length === 0) return null;
  return (
    <section className="sh-block" id="ft-options">
      <h3 className="sh-head">
        Options <span className="sh-say">{keys.length}</span>
      </h3>
      <div className="sh-rows">
        <FitterOptionRows ctx={ctx} options={options} path={[]} onChange={onChange} />
      </div>
    </section>
  );
}

// The fits that use it, each a link to its screen
function UsedByBlock({ path }: { path: string }) {
  const { go } = useStudio();
  const references = (useReferences(path).data ?? []).filter((r) => r.folder === 'setups');
  return (
    <section className="sh-block" id="ft-used">
      <h3 className="sh-head">
        Used by <span className="sh-say">{references.length === 1 ? '1 fit' : `${references.length} fits`}</span>
      </h3>
      {references.length === 0 ? (
        <p className="sh-say">No fit uses it yet.</p>
      ) : (
        <ul className="ft-uses">
          {references.map((r) => (
            <li key={r.name}>
              <button type="button" className="ft-use" onClick={() => go({ kind: 'block', folder: 'setups', name: r.name })}>
                {r.name}
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

// The fitters of the library side by side, by family, as each declares
// itself; its own marked
function FitterKinds({ kinds, types, current }: { kinds: FitterKind[]; types: TypeChoice[]; current: string | null }) {
  const yes = (value: boolean) => <span className={value ? 'ft-yes' : 'ft-no'}>{value ? 'yes' : 'no'}</span>;
  return (
    <div className="ft-picture">
      <div className="ui-table-heading">
        <h2>The fitters of GBKFIT</h2>
        <span className="ui-table-count">{kinds.length}</span>
      </div>
      <p className="ft-note">Each gives its best solution and its uncertainty; these give more, and need more.</p>
      <table className="ov-table ft-kinds">
        <thead>
          <tr>
            <th>Fitter</th>
            <th>Kind</th>
            <th>Posterior</th>
            <th>Evidence</th>
            <th title="Whether it evaluates points at once, which workers share">In batches</th>
            <th title="The properties of the free parameters (in their params block) that it reads">Its free parameters take</th>
            <th>Needs</th>
          </tr>
        </thead>
        <tbody>
          {kinds.map((kind) => {
            const choice = types.find((t) => t.value === kind.type);
            const needs = [...kind.needs.map((need) => `the ${need}`), ...(kind.min_free > 1 ? [`at least ${kind.min_free} free`] : [])];
            return (
              <tr key={kind.type} className="ft-kind" aria-current={kind.type === current || undefined} title={choice?.description}>
                <td>
                  <span className="ov-name">{choice?.label ?? kind.type}</span>
                  <small className="ft-type">{kind.type}</small>
                </td>
                <td>{kind.family_title}</td>
                <td>{yes(kind.gives.includes('posterior'))}</td>
                <td>{yes(kind.gives.includes('evidence'))}</td>
                <td>{yes(kind.batches)}</td>
                <td className="ft-takes">{kind.properties ? kind.properties.join(', ') : 'those of its optimizer'}</td>
                <td>{needs.length ? needs.join('; ') : <span className="ft-no">—</span>}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
