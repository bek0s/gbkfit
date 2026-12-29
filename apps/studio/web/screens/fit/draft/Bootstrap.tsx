// The bootstrap of a fit (its section bootstrap; see the library's
// BootstrapOptions), off while there is none: whether its errors come from
// refits of its model plus its residuals redrawn, and the options of those,
// a row each (see OptionRows). How the residuals are redrawn is a choice of
// the library's schemes, or the library's own for each dataset (auto).
import { withoutKey, type Options } from '@/entities/fit/recipe';
import {
  isObject,
  memberOf,
  optionAbout,
  optionTitle,
  propertiesOf,
  retyped,
  titleOf,
  typesOf,
  type Defs,
} from '@/entities/library/schema';
import { useStudio } from '@/entities/project/studio';
import type { EditedBlock } from '@/features/drafts/editing';
import { OptionRow, OptionRows, type RowsContext } from '@/features/options/OptionRows';
import { ChoiceBox, Row } from '@/shared/ui/field/fields';
import { ProblemField } from '@/shared/ui/state/Problems';

export function BootstrapBlock({
  project,
  setup,
  draft,
  blocks,
  defs,
}: {
  project: string;
  setup: Options;
  draft: EditedBlock;
  blocks: Record<string, string[]>;
  defs: Defs;
}) {
  const { go } = useStudio();
  const own = isObject(setup.bootstrap) ? setup.bootstrap : null;
  const node = defs.BootstrapOptions;
  const { scheme, ...rest } = propertiesOf(node);
  const set = (next: Options | null) =>
    draft.edit((s) => (next === null ? withoutKey(s, 'bootstrap') : { ...s, bootstrap: next }));
  const ctx: RowsContext = {
    defs,
    project,
    blocks,
    none: 'auto',
    openBlock: (folder, name) => go({ kind: 'block', folder, name }),
  };
  const about =
    'Its errors from refits of the model plus its residuals, redrawn in blocks that keep the noise that a beam correlates. Without it, they are those of its covariance, which count the pixels of a beam once (bootstrap)';
  return (
    <section className="sh-block">
      <ProblemField path={['bootstrap']} label="The bootstrap">
        <div className="sh-rows">
          <Row
            heading
            title="Bootstrap"
            titleProps={{ title: about }}
            box={
              <ChoiceBox
                label="Bootstrap"
                text={own ? 'On' : 'Off'}
                faint={!own}
                title={about}
                entries={[
                  { label: 'Off', current: !own, onClick: () => set(null) },
                  {
                    label: 'On',
                    current: own !== null,
                    onClick: () => !own && set({ nsamples: rest.nsamples.default }),
                  },
                ]}
              />
            }
          />
          {own && (
            <>
              {/* (always written, so that the file says it) */}
              <OptionRow
                ctx={ctx}
                name="nsamples"
                node={rest.nsamples}
                value={own.nsamples}
                path={['bootstrap', 'nsamples']}
                onChange={(next) => set({ ...own, nsamples: next ?? rest.nsamples.default })}
              />
              <SchemeRows
                ctx={ctx}
                title={optionTitle(scheme, 'scheme')}
                about={optionAbout(scheme, 'scheme')}
                value={own.scheme}
                onChange={(next) =>
                  set(next === undefined ? withoutKey(own, 'scheme') : { ...own, scheme: next })
                }
              />
              <OptionRows
                ctx={ctx}
                node={node}
                keys={Object.keys(rest).filter((key) => key !== 'nsamples')}
                value={own}
                path={['bootstrap']}
                onChange={set}
              />
            </>
          )}
        </div>
      </ProblemField>
    </section>
  );
}

// How the residuals are redrawn: a scheme for all the datasets and its
// options, or the library's own (auto); or schemes by observation, as the
// file gives them
function SchemeRows({
  ctx,
  title,
  about,
  value,
  onChange,
}: {
  ctx: RowsContext;
  title: string;
  about: string;
  value: unknown;
  onChange: (value: Options | undefined) => void;
}) {
  const path = ['bootstrap', 'scheme'];
  const own = isObject(value) && typeof value.type === 'string' ? value : null;
  const member = own && memberOf(ctx.defs, 'bootstrap_scheme', own.type);
  return (
    <ProblemField path={path} label={title}>
      {isObject(value) && !own ? (
        <Row
          title={title}
          box={<span className="sh-num sh-text ob-ro">by observation, in the file</span>}
        />
      ) : (
        <Row
          title={title}
          titleProps={{ title: about }}
          box={
            <ChoiceBox
              label={title}
              text={own ? titleOf(ctx.defs, 'bootstrap_scheme', String(own.type)) : 'Auto'}
              faint={!own}
              entries={[
                {
                  label: 'Auto',
                  description:
                    'In blocks of twice the PSF and the LSF for data on pixels; from their errors for the others',
                  current: !own,
                  onClick: () => onChange(undefined),
                },
                ...typesOf(ctx.defs, 'bootstrap_scheme').map((t) => ({
                  label: t.label,
                  description: t.description,
                  current: t.value === own?.type,
                  onClick: () =>
                    t.value !== own?.type &&
                    onChange(retyped(ctx.defs, 'bootstrap_scheme', own ?? {}, t.value)),
                })),
              ]}
            />
          }
        />
      )}
      {own && member && (
        <OptionRows
          ctx={ctx}
          node={member}
          keys={Object.keys(propertiesOf(member)).filter((key) => key !== 'type')}
          value={own}
          path={path}
          onChange={onChange}
        />
      )}
    </ProblemField>
  );
}
