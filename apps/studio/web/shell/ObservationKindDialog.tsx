// A new observation: its name, then what it is made of: a dataset of the
// project, whose pixels, channels and beam it takes, of the kind of such
// data; or a kind (as the observation screen asks first, see
// screens/observation), of what the library starts an observation of the
// kind with (its start configuration). It is then opened.
import { useState } from 'react';
import { useCreateBlock, useDatasetGives, useProject, useSchema } from '../api/queries';
import { memberOf, startOfMember, titleOf, type Defs, type Options } from '../components/schema';
import { kindsOf, observationOf } from '../screens/observation/model';
import { NavItem, TextField } from '../components/ui/basics';
import { Dialog } from '../components/ui/overlays';
import { useStudio } from '../studio';
import type { AdderProps } from './Making';

export function ObservationKindDialog({ project, folder, onDone }: AdderProps) {
  const { go } = useStudio();
  const create = useCreateBlock(project);
  const gives = useDatasetGives();
  const info = useProject(project).data;
  const defs = useSchema().data?.$defs as Defs | undefined;
  const [name, setName] = useState('');
  const named = name.trim();
  const make = (content: Options) =>
    create.mutate(
      { folder, name: named, content },
      {
        onSuccess: () => {
          onDone();
          go({ kind: 'block', folder, name: named });
        },
      },
    );
  const makeLike = (dataset: string) => {
    create.reset();
    gives.mutate({ project, dataset }, { onSuccess: (given) => make(observationOf(given, defs)) });
  };
  const item = (key: string, title: string, line: string, onClick: () => void) => (
    <NavItem
      key={key}
      disabled={!named || gives.isPending || create.isPending}
      title={named ? undefined : 'Name it first'}
      label={
        <>
          <b>{title}</b>
          <span>{line}</span>
        </>
      }
      onClick={onClick}
    />
  );
  const datasets = info?.pieces.datasets ?? [];
  const lineOf = (dataset: string) => {
    if (gives.isPending && gives.variables.dataset === dataset) return 'Reading it…';
    const type = info?.types.datasets?.[dataset];
    return type ? titleOf(defs, 'dataset', type) : ' ';
  };
  const error = gives.error ?? create.error;
  return (
    <Dialog title="New observation" onClose={onDone}>
      <div className="naming">
        <TextField autoFocus mono value={name} placeholder="name, e.g. ngc1313" label="The name of the new observation" onChange={setName} />
        <p className="naming-note">A name can have folders, e.g. ngc1313/hi.</p>
        <div className="kinds">
          {datasets.length > 0 && (
            <section>
              <h3 className="eyebrow">Like a dataset: its pixels, channels and beam</h3>
              <div className="kinds-few">{datasets.map((dataset) => item(dataset, dataset, lineOf(dataset), () => makeLike(dataset)))}</div>
            </section>
          )}
          <section>
            {datasets.length > 0 && <h3 className="eyebrow">Of a kind</h3>}
            {kindsOf(defs).map((kind) => item(kind.type, kind.title, kind.line, () => make({ type: kind.type, ...startOfMember(memberOf(defs, 'observation', kind.type)) })))}
          </section>
        </div>
        {error && <p className="error">{error.message}</p>}
      </div>
    </Dialog>
  );
}
