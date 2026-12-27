// The bootstrap of a fit (its section bootstrap; see the library's
// BootstrapOptions), off while there is none: whether its errors come from
// refits of its model plus its residuals redrawn, and the options of those,
// a row each (see OptionRows). How the residuals are redrawn is a choice of
// the library's schemes, or the library's own for each dataset (auto).
import { useStudio } from '../../studio';
import { OptionRow, OptionRows, type RowsContext } from '../../components/OptionRows';
import { ProblemField } from '../../components/Problems';
import { isObject, memberOf, optionAbout, optionTitle, propertiesOf, retyped, typesOf, type Defs } from '../../components/schema';
import { Choice } from '../../components/ui/inputs';
import { ChoiceBox, Row } from '../../components/ui/rows';
import type { EditedBlock } from '../editing';
import { withoutKey, type Options } from './recipe';

export function BootstrapBlock({ project, setup, draft, blocks, defs }: { project: string; setup: Options; draft: EditedBlock; blocks: Record<string, string[]>; defs: Defs }) {
  const { go } = useStudio();
  const own = isObject(setup.bootstrap) ? setup.bootstrap : null;
  const node = defs.BootstrapOptions;
  const { scheme, ...rest } = propertiesOf(node);
  const set = (next: Options | null) => draft.edit((s) => (next === null ? withoutKey(s, 'bootstrap') : { ...s, bootstrap: next }));
  const ctx: RowsContext = { defs, project, blocks, none: 'auto', openBlock: (folder, name) => go({ kind: 'block', folder, name }) };
  const about = "Its errors from refits of the model plus its residuals, redrawn in blocks that keep the noise that a beam correlates. Without it, they are those of its covariance, which count the pixels of a beam once (bootstrap)";
  return (
    <section className="sh-block" id="fx-bootstrap">
      <h3 className="sh-head">Errors of its values</h3>
      <ProblemField path={['bootstrap']} label="The bootstrap">
        <div className="sh-rows">
          <Row
            title="Bootstrap"
            titleProps={{ title: about }}
            sub="errors from refits"
            box={
              <ChoiceBox
                label="Bootstrap"
                text={<span data-default={own ? undefined : true}>{own ? 'on' : 'off'}</span>}
                title={about}
                width={160}
                entries={[
                  { label: 'Off', current: !own, onClick: () => set(null) },
                  { label: 'On', current: own !== null, onClick: () => !own && set({ nsamples: rest.nsamples.default }) },
                ]}
              />
            }
          />
          {own && (
            <div className="ob-group">
              {/* (always written, so that the file says it) */}
              <OptionRow ctx={ctx} name="nsamples" node={rest.nsamples} value={own.nsamples} path={['bootstrap', 'nsamples']} onChange={(next) => set({ ...own, nsamples: next ?? rest.nsamples.default })} />
              <SchemeRows ctx={ctx} title={optionTitle(scheme, 'scheme')} about={optionAbout(scheme, 'scheme')} value={own.scheme} onChange={(next) => set(next === undefined ? withoutKey(own, 'scheme') : { ...own, scheme: next })} />
              <OptionRows ctx={ctx} node={node} keys={Object.keys(rest).filter((key) => key !== 'nsamples')} value={own} path={['bootstrap']} onChange={set} />
            </div>
          )}
        </div>
      </ProblemField>
    </section>
  );
}

// How the residuals are redrawn: a scheme for all the datasets and its
// options, or the library's own (auto); or schemes by observation, as the
// file gives them
function SchemeRows({ ctx, title, about, value, onChange }: { ctx: RowsContext; title: string; about: string; value: unknown; onChange: (value: Options | undefined) => void }) {
  const AUTO = 'auto';
  const path = ['bootstrap', 'scheme'];
  const own = isObject(value) && typeof value.type === 'string' ? value : null;
  const member = own && memberOf(ctx.defs, 'bootstrap_scheme', own.type);
  return (
    <ProblemField path={path} label={title}>
      {isObject(value) && !own ? (
        <Row title={title} wideBox box={<span className="sh-num ob-ro fx-ro">by observation, in the file</span>} />
      ) : (
        <Row
          title={title}
          titleProps={{ title: about }}
          wideBox
          box={
            <Choice
              label={title}
              value={own ? String(own.type) : AUTO}
              onChange={(next) => onChange(next === AUTO ? undefined : retyped(ctx.defs, 'bootstrap_scheme', own ?? {}, next))}
              items={[{ value: AUTO, label: 'Auto', description: 'In blocks of twice the PSF and the LSF for data on pixels; from their errors for the others' }, ...typesOf(ctx.defs, 'bootstrap_scheme')]}
            />
          }
        />
      )}
      {own && member && <OptionRows ctx={ctx} node={member} keys={Object.keys(propertiesOf(member)).filter((key) => key !== 'type')} value={own} path={path} onChange={onChange} />}
    </ProblemField>
  );
}
