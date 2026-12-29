import { useState } from 'react';
import { openProject } from '@/entities/project/place';
import { useCreateProject } from '@/shared/api/queries';
import { Button } from '@/shared/ui/button/Button';
import { TextField } from '@/shared/ui/field/TextField';
import { Dialog } from '@/shared/ui/overlay/overlays';

// A new project: its folder in the workspace, made with the folders of its
// blocks; it opens once made
export function NewProjectDialog({ onClose }: { onClose: () => void }) {
  const create = useCreateProject();
  const [path, setPath] = useState('');
  const folder = path.trim();
  return (
    <Dialog title="New project" onClose={onClose}>
      <form
        className="dialog-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (!folder) return;
          create.mutate(folder, {
            onSuccess: (made) => {
              onClose();
              openProject(made.path);
            },
          });
        }}
      >
        <TextField value={path} placeholder="Name" label="Name" onChange={setPath} />
        {create.error && <p className="error">{create.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button kind="primary" type="submit" disabled={!folder || create.isPending}>
            Create
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
