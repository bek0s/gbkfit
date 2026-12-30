// The dialog that exports the saved recipe of a fit as a zip file, to run it on another computer.
// It says how to run the recipe there, lists the data files with their sizes, and asks whether to
// include them.
import { useState } from 'react';
import { recipeExportUrl, useRecipeExport } from '@/entities/fit/queries';
import { sizeText } from '@/shared/lib/format';
import { download } from '@/shared/lib/save';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { FormDialog } from '@/shared/ui/overlay/Dialog';
import { DialogList } from '@/shared/ui/overlay/DialogList';
import styles from './ExportRecipeDialog.module.css';

interface Props {
  project: string;
  setup: string;
  onClose: () => void;
}

export function ExportRecipeDialog({ project, setup, onClose }: Props) {
  const { data: recipe, error } = useRecipeExport(project, setup);
  const [withFiles, setWithFiles] = useState(true);
  const files = recipe?.files ?? [];
  const size = sizeText(files.reduce((sum, file) => sum + file.size, 0));
  const save = () => {
    download(recipeExportUrl(project, setup, withFiles), `${recipe?.name}.zip`);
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
          <code>{recipe.command}</code>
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
