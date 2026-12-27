// The dialog that exports the recipe of a fit (its file, as saved) as a
// zip that runs on another computer: how it runs there, the files that it
// names, with their sizes, and whether they go with it.
import { useState } from 'react';
import { tokenUrl } from '../api/client';
import { useRecipe } from '../api/queries';
import { sizeText } from '../components/format';
import { download } from '../components/save';
import { Button } from '../components/ui/basics';
import { Check } from '../components/ui/inputs';
import { Dialog } from '../components/ui/overlays';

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
    <Dialog title="Export the recipe" onClose={onClose}>
      <div className="dialog-form">
        {recipe && (
          <>
            <p>A zip that runs on any computer with GBKFIT, on its processor (the device chosen here is left out). In its folder, run:</p>
            <code>gbkfit-cli fit {recipe.name}.yaml</code>
          </>
        )}
        {files.length > 0 && (
          <>
            <Check checked={withFiles} onChange={setWithFiles} label={`With the files that it names, ${size}`} />
            <ul className="export-files" data-left={!withFiles || undefined}>
              {files.map((file) => (
                <li key={file.name}>
                  <span className="mono">{file.name}</span>
                  <small>{sizeText(file.size)}</small>
                </li>
              ))}
            </ul>
            {!withFiles && <p>It runs once they are in its folder, by these names.</p>}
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
