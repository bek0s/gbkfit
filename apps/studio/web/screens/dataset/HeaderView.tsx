// The header of the data of an item, as it is in its file (the cards of
// its array, an HDU, in mono), in the room of the pictures: of the item
// chosen, if there are several (by its title), its file and HDU over it.
import { useState } from 'react';
import { useHeader } from '../../api/queries';
import { MiddleCut } from '../../components/ui/cut';
import { Choice } from '../../components/ui/inputs';
import { ToolBar } from '../../components/ui/views';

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
          <Choice
            items={sources.map(({ key, title, path, hdu }) => ({ value: key, label: title, description: `${path.split('/').pop()} · HDU ${hdu}` }))}
            value={source?.key ?? ''}
            label="The header of"
            onChange={setChosen}
          />
        )}
        {source && <MiddleCut text={`${source.path.split('/').pop()} · HDU ${source.hdu}`} title={source.path} className="ds-header-file" />}
      </ToolBar>
      <pre className="picture-text">{header.data ? header.data.cards.join('\n') : header.error ? header.error.message : 'Reading…'}</pre>
    </>
  );
}
