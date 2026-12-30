import { retyped } from '@/entities/library/newItems';
import {
  optionAbout,
  optionTitle,
  propertiesOf,
  typesOf,
  type Defs,
} from '@/entities/library/schema';
import { OptionsContext, useOptionsScope } from '@/features/options/context';
import { MemberOptions, OptionRow, OptionRows } from '@/features/options/OptionRow';
import { isObject, withKey, type Options } from '@/shared/lib/options';
import { ReadBox } from '@/shared/ui/field/Box';
import { OnOff } from '@/shared/ui/field/OnOff';
import { Select } from '@/shared/ui/field/Select';
import { PlainSection } from '@/shared/ui/sheet/PlainSection';
import { Row, Rows } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useRecipe } from './context';

const ABOUT =
  'Its errors from refits of the model plus its residuals, redrawn in blocks that keep the noise that a beam correlates. Without it, they are those of its covariance, which count the pixels of a beam once (bootstrap)';

// Whether the errors of a fit come from a bootstrap, i.e. from refits of the model plus redrawn
// residuals, and a row for each option of the refits
export function BootstrapSection({ defs }: { defs: Defs }) {
  const { setup, edit, pieces } = useRecipe();
  const own = isObject(setup.bootstrap) ? setup.bootstrap : null;
  const node = defs.BootstrapOptions;
  const { scheme, ...rest } = propertiesOf(node);
  const set = (next: Options | null) => edit((now) => withKey(now, 'bootstrap', next ?? undefined));
  return (
    <OptionsContext value={{ defs, pieces, emptyNumber: 'auto' }}>
      <PlainSection>
        <ProblemField path={['bootstrap']} label="The bootstrap">
          <Rows>
            <Row
              heading
              label="Bootstrap"
              about={ABOUT}
              control={
                <OnOff
                  label="Bootstrap"
                  title={ABOUT}
                  on={own !== null}
                  onChange={(on) => set(on ? { nsamples: rest.nsamples.default } : null)}
                />
              }
            />
            {own && (
              <>
                {/* The number of refits is always written, so that the file says it */}
                <OptionRow
                  name="nsamples"
                  node={rest.nsamples}
                  value={own.nsamples}
                  path={['bootstrap', 'nsamples']}
                  onChange={(next) => set({ ...own, nsamples: next ?? rest.nsamples.default })}
                />
                <SchemeRows
                  title={optionTitle(scheme, 'scheme')}
                  about={optionAbout(scheme, 'scheme')}
                  value={own.scheme}
                  onChange={(next) => set(withKey(own, 'scheme', next))}
                />
                <OptionRows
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
      </PlainSection>
    </OptionsContext>
  );
}

// How the residuals are redrawn. It is one scheme with its options for all datasets, or what the
// library uses for each. A file can also have a scheme for each observation, which is only shown.
function SchemeRows({
  title,
  about,
  value,
  onChange,
}: {
  title: string;
  about: string;
  value: unknown;
  onChange: (value: Options | undefined) => void;
}) {
  const { defs } = useOptionsScope();
  const path = ['bootstrap', 'scheme'];
  const own = isObject(value) && typeof value.type === 'string' ? value : null;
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
                ...typesOf(defs, 'bootstrap_scheme'),
              ]}
              onChange={(type) =>
                onChange(
                  type === null ? undefined : retyped(defs, 'bootstrap_scheme', own ?? {}, type),
                )
              }
            />
          }
        />
      )}
      {own && (
        <MemberOptions family="bootstrap_scheme" value={own} path={path} onChange={onChange} />
      )}
    </ProblemField>
  );
}
