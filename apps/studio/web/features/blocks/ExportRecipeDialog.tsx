// The dialog that exports the recipe of a fit (its file, as saved) as a
// zip that runs on another computer: how it runs there, the files that it
// names, with their sizes, and whether they go with it.
import { useState } from 'react';
import { tokenUrl } from '@/shared/api/client';
import { useRecipe } from '@/shared/api/queries';
import { sizeText } from '@/shared/lib/format';
import { download } from '@/shared/lib/save';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { FormDialog } from '@/shared/ui/overlay/Dialog';
import { DialogList } from '@/shared/ui/overlay/DialogList';
import styles from './ExportRecipeDialog.module.css';

export function ExportRecipeDialog({ path, onClose }: { path: string; onClose: () => void }) {
  const { data: recipe, error } = useRecipe(path);
  const [withFiles, setWithFiles] = useState(true);
  const files = recipe?.files ?? [];
  const size = sizeText(files.reduce((sum, file) => sum + file.size, 0));
  const save = () => {
    const file = path.split('/').map(encodeURIComponent).join('/');
    download(tokenUrl(`/recipe-zips/${file}?files=${withFiles}`), `${recipe?.name}.zip`);
    onClose();
  };
  return (
    <FormDialog
      title="Export recipe"
      action="Export"
      disabled={!recipe}
      error={error}
      onSubmit={save}
      onClose={onClose}
    >
      {recipe && (
        <>
          <p>A zip, to run with:</p>
          <code className="mono">{recipe.command}</code>
        </>
      )}
      {files.length > 0 && (
        <>
          <div className={styles.choice}>
            <Checkbox
              checked={withFiles}
              onChange={setWithFiles}
              label={`With its data files, ${size}`}
            />
          </div>
          <DialogList
            label="The files"
            items={files.map(({ name, size: bytes }) => ({
              key: name,
              name,
              note: sizeText(bytes),
            }))}
            faint={!withFiles}
          />
          {!withFiles && <p>It needs them in its folder, by these names.</p>}
        </>
      )}
    </FormDialog>
  );
}
