// The header of the data of an item, as it is in its file (the cards of
// its array, an HDU, in mono), in the room of the pictures: of the item
// chosen, if there are several (by its title), its file and HDU over it.
import { useState } from 'react';
import { useHeader } from '@/shared/api/queries';
import { ChoiceBox } from '@/shared/ui/field/fields';
import { MiddleCut } from '@/shared/ui/text/truncate';
import { ToolBar } from '@/shared/ui/view/views';

export interface HeaderSource {
  key: string;
  title: string;
  path: string;
  hdu: number;
}

export function HeaderView({ sources }: { sources: HeaderSource[] }) {
  const [chosen, setChosen] = useState(sources[0]?.key ?? '');
  const source = sources.find((one) => one.key === chosen) ?? sources[0];
  const header = useHeader(source?.path ?? null, source?.hdu ?? 0);
  return (
    <>
      <ToolBar>
        {sources.length > 1 && (
          <ChoiceBox
            label="The header of"
            text={source?.title ?? ''}
            entries={sources.map(({ key, title, path, hdu }) => ({
              label: title,
              description: `${path.split('/').pop()} · HDU ${hdu}`,
              current: key === source?.key,
              onClick: () => setChosen(key),
            }))}
          />
        )}
        {source && (
          <MiddleCut
            text={`${source.path.split('/').pop()} · HDU ${source.hdu}`}
            title={source.path}
            className="ds-header-file"
          />
        )}
      </ToolBar>
      <pre className="picture-text">
        {header.data
          ? header.data.cards.join('\n')
          : header.error
            ? header.error.message
            : 'Reading…'}
      </pre>
    </>
  );
}
