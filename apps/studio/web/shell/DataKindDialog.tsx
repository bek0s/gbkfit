// The first step of adding data: what kind of data it is, of the kinds of
// datasets of the library, in its order (those the dataset screen cannot
// add yet, off). The dataset screen then asks for its files (see
// screens/dataset).
import { useSchema } from '../api/queries';
import type { Defs } from '../components/SchemaForm';
import { NavItem } from '../components/ui/basics';
import { Dialog } from '../components/ui/overlays';
import { kindOfType } from '../screens/dataset/model';
import { typesOf } from '../screens/galaxy/schema';
import { kindLine } from '../screens/observation/model';
import { useStudio } from '../studio';
import type { AdderProps } from './Making';

export function DataKindDialog({ onDone }: AdderProps) {
  const { go } = useStudio();
  const defs = useSchema().data?.$defs as Defs | undefined;
  return (
    <Dialog title="Add data: what kind of data?" onClose={onDone}>
      <div className="kinds">
        {typesOf(defs, 'dataset').map((type) => {
          const kind = kindOfType(type.value);
          return (
            <NavItem
              key={type.value}
              disabled={kind === undefined}
              title={kind === undefined ? 'Comes in a later step' : undefined}
              label={
                <>
                  <b>{type.label}</b>
                  <span>{kindLine(type.description)}</span>
                </>
              }
              onClick={() => {
                if (kind === undefined) return;
                onDone();
                go({ kind: 'new-dataset', data: kind });
              }}
            />
          );
        })}
      </div>
    </Dialog>
  );
}
