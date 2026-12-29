// The dialog that exports the recipe of a fit (its file, as saved) as a
// zip that runs on another computer: how it runs there, the files that it
// names, with their sizes, and whether they go with it.
import { useState } from 'react';
import { tokenUrl } from '@/shared/api/client';
import { useRecipe } from '@/shared/api/queries';
import { sizeText } from '@/shared/lib/format';
import { download } from '@/shared/lib/save';
import { Button } from '@/shared/ui/button/buttons';
import { Check } from '@/shared/ui/field/inputs';
import { Dialog, DialogList } from '@/shared/ui/overlay/overlays';

export function ExportRecipeDialog({ path, onClose }: { path: string; onClose: () => void }) {
  const { data: recipe, error } = useRecipe(path);
  const [withFiles, setWithFiles] = useState(true);
  const files = recipe?.files ?? [];
  const size = sizeText(files.reduce((sum, file) => sum + file.size, 0));
  const save = () => {
    const file = path.split('/').map(encodeURIComponent).join('/');
    download(tokenUrl(`/api/v1/recipe-zips/${file}?files=${withFiles}`), `${recipe?.name}.zip`);
    onClose();
  };
  return (
    <Dialog title="Export recipe" onClose={onClose}>
      <div className="dialog-form">
        {recipe && (
          <>
            <p>A zip, to run with:</p>
            <code className="mono">{recipe.command}</code>
          </>
        )}
        {files.length > 0 && (
          <>
            <Check
              checked={withFiles}
              onChange={setWithFiles}
              label={`With its data files, ${size}`}
            />
            <DialogList
              label="The files"
              items={files.map(({ name, size: bytes }) => ({
                key: name,
                name,
                note: sizeText(bytes),
              }))}
              isFaint={!withFiles}
            />
            {!withFiles && <p>It needs them in its folder, by these names.</p>}
          </>
        )}
        {error && <p className="error">{error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button kind="primary" disabled={!recipe} onClick={save}>
            Export
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
