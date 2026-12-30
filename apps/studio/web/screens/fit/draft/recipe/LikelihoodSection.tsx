import { retyped } from '@/entities/library/newItems';
import { memberOf, propertiesOf, typesOf } from '@/entities/library/schema';
import { MemberOptions } from '@/features/options/OptionRow';
import { isObject, withKey, type Options } from '@/shared/lib/options';
import { Select } from '@/shared/ui/field/Select';
import { countText, MoreRows } from '@/shared/ui/sheet/MoreRows';
import { PlainSection } from '@/shared/ui/sheet/PlainSection';
import { Row } from '@/shared/ui/sheet/Row';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useRecipe } from './context';
import { ModelRows } from './ModelRows';

// That of the library while none is given
const DEFAULT = 'gauss';

// The likelihood of the observations: one for all, or one for each, as the file gives
// them, which are not edited here
export function LikelihoodSection() {
  const { setup, edit, defs } = useRecipe();
  const { likelihoods } = setup;
  const own = isObject(likelihoods) && typeof likelihoods.type === 'string' ? likelihoods : null;
  const type = own ? String(own.type) : DEFAULT;
  const member = memberOf(defs, 'likelihood', type);
  const given = Object.keys(propertiesOf(member)).filter(
    (key) => key !== 'type' && own?.[key] != null,
  );
  const set = (next: Options) => {
    const isDefault = Object.keys(next).length === 1 && next.type === DEFAULT;
    edit((now) => withKey(now, 'likelihoods', isDefault ? undefined : next));
  };
  return (
    <PlainSection>
      <ProblemField path={['likelihoods']} label="The likelihood">
        {isObject(likelihoods) && !own ? (
          <Row
            heading
            label="Likelihood"
            control={<Note inline>By observation, in the file</Note>}
          />
        ) : (
          <>
            <ModelRows>
              <Row
                heading
                label="Likelihood"
                control={
                  <Select
                    label="The likelihood of the observations"
                    value={type}
                    options={typesOf(defs, 'likelihood')}
                    byDefault={!own}
                    onChange={(next) => set(retyped(defs, 'likelihood', own ?? {}, next))}
                  />
                }
              />
            </ModelRows>
            {defs && member && (
              <MoreRows
                id="likelihood-options"
                title="Its options"
                summary={countText(given.length)}
              >
                <ModelRows>
                  <MemberOptions
                    family="likelihood"
                    value={own ?? { type }}
                    path={['likelihoods']}
                    onChange={set}
                  />
                </ModelRows>
              </MoreRows>
            )}
          </>
        )}
      </ProblemField>
    </PlainSection>
  );
}
