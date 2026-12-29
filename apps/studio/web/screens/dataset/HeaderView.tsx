// The header of the data of an item, as it is in its file (the cards of
// its array, an HDU, in mono), in the room of the pictures: of the item
// chosen, if there are several (by its title), its file and HDU over it.
import { useState } from 'react';
import { useDataHeader } from '@/entities/dataset/files';
import { Select } from '@/shared/ui/field/Select';
import { MiddleCut } from '@/shared/ui/text/MiddleCut';
import { ToolBar } from '@/shared/ui/view/ToolBar';
import styles from './HeaderView.module.css';

export interface HeaderSource {
  key: string;
  title: string;
  path: string;
  hdu: number;
}

export function HeaderView({ sources }: { sources: HeaderSource[] }) {
  const [chosen, setChosen] = useState(sources[0]?.key ?? '');
  const source = sources.find((one) => one.key === chosen) ?? sources[0];
  const header = useDataHeader(source?.path ?? null, source?.hdu ?? 0);
  return (
    <>
      <ToolBar>
        {sources.length > 1 && (
          <Select
            label="The header of"
            value={source.key}
            options={sources.map(({ key, title, path, hdu }) => ({
              value: key,
              label: title,
              description: `${path.split('/').pop()} · HDU ${hdu}`,
            }))}
            onChange={setChosen}
          />
        )}
        {source && (
          <MiddleCut
            text={`${source.path.split('/').pop()} · HDU ${source.hdu}`}
            title={source.path}
            className={styles.file}
          />
        )}
      </ToolBar>
      <pre className={styles.cards}>
        {header.data
          ? header.data.cards.join('\n')
          : header.error
            ? header.error.message
            : 'Reading…'}
      </pre>
    </>
  );
}
