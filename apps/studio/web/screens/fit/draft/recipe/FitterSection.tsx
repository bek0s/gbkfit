import { typesOf, type Defs } from '@/entities/library/schema';
import { openPiece } from '@/entities/location/pageLocation';
import { usePieces } from '@/entities/piece/queries';
import {
  FitterOptionRows,
  FitterRow,
  fitterOptionsText,
  useFitterOptions,
} from '@/features/options/fitterOptions';
import { isObject, withKey, type Options } from '@/shared/lib/options';
import { Button } from '@/shared/ui/button/Button';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { PlainSection } from '@/shared/ui/sheet/PlainSection';
import { Fact, RowActions } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useRecipe } from './context';

// The fitter of the fit. It can be a fitter of the project, which all fits that name it share. A
// button opens it, and another copies it into the fit. It can also be written in the fit itself,
// with a type of the library and a row for each of its options.
export function FitterSection({ defs }: { defs: Defs }) {
  const { project, setup, edit, pieces } = useRecipe();
  const { fitter } = setup;
  const named = typeof fitter === 'string' ? fitter : null;
  const own = isObject(fitter) ? fitter : null;
  const shared = pieces.fitters ?? [];
  const sharedPieces = usePieces(project, 'fitters', shared);
  const shown = useFitterOptions(project, fitter);
  const types = typesOf(defs, 'fitter');
  const set = (next: unknown) => edit((now) => withKey(now, 'fitter', next));
  const textOf = (options: Options) =>
    [
      types.find(({ value }) => value === options.type)?.label ?? String(options.type ?? ''),
      fitterOptionsText(defs, options),
    ]
      .filter(Boolean)
      .join(', ');
  const ofProject: MenuEntry[] = [
    ...(shared.length > 0 ? [{ section: 'Of the project' }] : []),
    ...shared.map((name, i) => {
      const options = sharedPieces[i]?.content;
      return {
        label: name,
        description: options && textOf(options),
        current: name === named,
        onClick: () => set(name),
      };
    }),
  ];
  return (
    <PlainSection>
      <ProblemField path={['fitter']} label="The fitter">
        <FitterRow options={shown ?? null} name={named} others={ofProject} onChange={set} />
        {own && <FitterOptionRows options={own} path={['fitter']} onChange={set} />}
      </ProblemField>
      {named && (
        <>
          <Fact label="Of the project">
            {shown ? textOf(shown) : shown === undefined ? 'Reading…' : `No fitter ${named}`}
          </Fact>
          <RowActions>
            {shared.includes(named) && (
              <Button kind="small" onClick={() => openPiece('fitters', named)}>
                Open {named}
              </Button>
            )}
            {shown && (
              <Button
                kind="small"
                title="A copy of it in this fit, to change here alone"
                onClick={() => set({ ...shown })}
              >
                Make it this fit's own
              </Button>
            )}
          </RowActions>
        </>
      )}
    </PlainSection>
  );
}
