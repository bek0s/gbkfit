// A new observation: its name, then its kind (as the observation screen
// asks first, see screens/observation), which decides the rest; made of
// what the library starts an observation of the kind with (its start
// configuration), then opened.
import { useState } from 'react';
import { useCreateBlock, useSchema } from '../api/queries';
import { startOfMember, type Defs } from '../components/SchemaForm';
import { NavItem, TextField } from '../components/ui/basics';
import { Dialog } from '../components/ui/overlays';
import { kindsOf, observationMember } from '../screens/observation/model';
import { useStudio } from '../studio';
import type { AdderProps } from './Making';

export function ObservationKindDialog({ project, folder, onDone }: AdderProps) {
  const { go } = useStudio();
  const create = useCreateBlock(project);
  const defs = useSchema().data?.$defs as Defs | undefined;
  const [name, setName] = useState('');
  const make = (type: string) => {
    const named = name.trim();
    if (!named) return;
    const content = { type, ...startOfMember(observationMember(defs, type)) };
    create.mutate(
      { folder, name: named, content },
      {
        onSuccess: () => {
          onDone();
          go({ kind: 'block', folder, name: named });
        },
      },
    );
  };
  return (
    <Dialog title="New observation" onClose={onDone}>
      <div className="naming">
        <TextField autoFocus mono value={name} placeholder="name, e.g. ngc1313" label="The name of the new observation" onChange={setName} />
        <p className="naming-note">Its kind makes it; a name can have folders, e.g. ngc1313/hi.</p>
        <div className="kinds">
          {kindsOf(defs).map((kind) => (
            <NavItem
              key={kind.type}
              disabled={!name.trim() || create.isPending}
              title={name.trim() ? undefined : 'Name it first'}
              label={
                <>
                  <b>{kind.title}</b>
                  <span>{kind.line}</span>
                </>
              }
              onClick={() => make(kind.type)}
            />
          ))}
        </div>
        {create.error && <p className="error">{create.error.message}</p>}
      </div>
    </Dialog>
  );
}
