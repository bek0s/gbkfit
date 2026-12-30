import { useState } from 'react';
import { openProject } from '@/entities/location/pageLocation';
import { useCreateProject } from '@/entities/project/queries';
import { TextField } from '@/shared/ui/field/TextField';
import { FormDialog } from '@/shared/ui/overlay/Dialog';

// A new project: its folder in the workspace, made with the folders of its
// pieces; it opens once made
export function NewProjectDialog({ onClose }: { onClose: () => void }) {
  const create = useCreateProject();
  const [path, setPath] = useState('');
  const folder = path.trim();
  return (
    <FormDialog
      title="New project"
      action="Create"
      disabled={!folder || create.isPending}
      error={create.error}
      onSubmit={() =>
        create.mutate(folder, {
          onSuccess: (made) => {
            onClose();
            openProject(made.path);
          },
        })
      }
      onClose={onClose}
    >
      <TextField value={path} placeholder="Name" label="Name" onChange={setPath} />
    </FormDialog>
  );
}
