import { datasetKindOf, type DatasetKind } from '@/entities/dataset/kinds';
import { useDefs } from '@/entities/library/queries';
import { typesOf } from '@/entities/library/schema';
import { Select } from '@/shared/ui/field/Select';
import styles from './KindRow.module.css';

// What kind of data a new dataset is of: those of the library, in its order, the ones that
// have no screen yet apart. Another starts its files anew.
export function KindRow({
  kind,
  onChange,
}: {
  kind: DatasetKind;
  onChange: (kind: DatasetKind) => void;
}) {
  const types = typesOf(useDefs(), 'dataset').map((type) => ({
    ...type,
    kind: datasetKindOf(type.value),
  }));
  return (
    <div className={styles.kind}>
      <b>Kind</b>
      <Select
        label="The kind of data"
        value={kind}
        options={[
          ...types.flatMap(({ label, kind: each }) => (each ? [{ value: each, label }] : [])),
          { section: 'Not in Studio yet' },
          ...types.flatMap(({ label, value, kind: each }) =>
            each ? [] : [{ value: value as DatasetKind, label, disabled: true }],
          ),
        ]}
        onChange={onChange}
      />
    </div>
  );
}
