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
  typesOf,
  type Defs,
} from '@/entities/library/schema';
import { openBlock } from '@/entities/project/place';
import type { EditedBlock } from '@/features/drafts/useEditedBlock';
import { OptionRow, OptionRows, type RowsContext } from '@/features/options/OptionRows';
import { ReadBox } from '@/shared/ui/field/Box';
import { OnOff } from '@/shared/ui/field/OnOff';
import { Select } from '@/shared/ui/field/Select';
import { SheetBlock } from '@/shared/ui/sheet/SheetBlock';
import { Row, Rows } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';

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
    openBlock,
  };
  const about =
    'Its errors from refits of the model plus its residuals, redrawn in blocks that keep the noise that a beam correlates. Without it, they are those of its covariance, which count the pixels of a beam once (bootstrap)';
  return (
    <SheetBlock>
      <ProblemField path={['bootstrap']} label="The bootstrap">
        <Rows>
          <Row
            heading
            label="Bootstrap"
            about={about}
            control={
              <OnOff
                label="Bootstrap"
                title={about}
                on={own !== null}
                onChange={(on) => set(on ? { nsamples: rest.nsamples.default } : null)}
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
        </Rows>
      </ProblemField>
    </SheetBlock>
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
        <Row label={title} control={<ReadBox>by observation, in the file</ReadBox>} />
      ) : (
        <Row
          label={title}
          about={about}
          control={
            <Select
              label={title}
              value={own ? String(own.type) : null}
              options={[
                {
                  value: null,
                  label: 'Auto',
                  description:
                    'In blocks of twice the PSF and the LSF for data on pixels; from their errors for the others',
                },
                ...typesOf(ctx.defs, 'bootstrap_scheme'),
              ]}
              onChange={(type) =>
                onChange(
                  type === null
                    ? undefined
                    : retyped(ctx.defs, 'bootstrap_scheme', own ?? {}, type),
                )
              }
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
