// What a new observation is of: a dataset of the project, whose pixels,
// channels and beam it takes, of the kind of such data; or a kind, of what
// the library starts an observation of the kind with (its start
// configuration). It is then made and opened (see Making).
import { useDatasetGives, useProject, useSchema } from '../api/queries';
import { memberOf, startOfMember, titleOf, type Defs, type Options } from '../components/schema';
import { kindsOf, observationOf } from '../screens/observation/model';
import { Button, NavItem } from '../components/ui/basics';
import { Dialog } from '../components/ui/overlays';
import { useMake } from './Making';

export function ObservationKindDialog({ project, onClose }: { project: string; onClose: () => void }) {
  const makeBlock = useMake();
  const gives = useDatasetGives();
  const info = useProject(project).data;
  const defs = useSchema().data?.$defs as Defs | undefined;
  const make = (options: Options) => {
    onClose();
    makeBlock('observations', options);
  };
  const makeLike = (dataset: string) => gives.mutate({ project, dataset }, { onSuccess: (given) => make(observationOf(given, defs)) });
  const item = (key: string, title: string, line: string, onClick: () => void) => (
    <NavItem
      key={key}
      disabled={gives.isPending}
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
  return (
    <Dialog title="New observation" wide={datasets.length > 0} onClose={onClose}>
      <div className="dialog-form">
        <div className="kinds">
          {datasets.length > 0 && (
            <section>
              <h3>Like a dataset</h3>
              <div className="kinds-list">{datasets.map((dataset) => item(dataset, dataset, lineOf(dataset), () => makeLike(dataset)))}</div>
            </section>
          )}
          <section>
            <h3>Of a kind</h3>
            <div className="kinds-list">{kindsOf(defs).map((kind) => item(kind.type, kind.title, kind.line, () => make({ type: kind.type, ...startOfMember(memberOf(defs, 'observation', kind.type)) })))}</div>
          </section>
        </div>
        {gives.error && <p className="error">{gives.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
        </div>
      </div>
    </Dialog>
  );
}
