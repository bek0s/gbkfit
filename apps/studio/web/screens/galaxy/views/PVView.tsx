import { useEvaluation, useView } from '@/entities/evaluation/queries';
import { useLastAnswer } from '@/shared/lib/useLast';
import { useGalaxyViews } from './context';
import { KeptView } from './KeptView';
import { PVPlot } from './PVPlot';

// The position-velocity diagram along the major axis, with the rotation of the galaxy, or along the
// minor axis. The server gives the position angle: that of the first component that has one (see
// Placement).
export function PVView({ axis }: { axis: 'major' | 'minor' }) {
  const { galaxy, scale } = useGalaxyViews();
  const cube = useLastAnswer(useEvaluation({ kind: 'galaxy', ...galaxy, view: 'sky', size: 128 }));
  const majorAxis = cube.data?.placement?.position_angle ?? 0;
  const diagram = useLastAnswer(
    useView(cube.data ?? null, {
      view: 'pv',
      item: null,
      kinds: ['model'],
      position_angle: axis === 'major' ? majorAxis : majorAxis + 90,
      // The middle of the cube, which is the centre of the galaxy
      centre_pixel: null,
      width: 1,
    }),
  );
  const rotation = axis === 'major' ? cube.data?.rotation : null;
  return (
    <KeptView
      answer={{
        data: diagram.data?.of.model,
        error: cube.error ?? diagram.error,
        isStale: cube.isStale || diagram.isStale,
      }}
    >
      {(pv) => (
        <PVPlot
          pv={pv}
          model={
            rotation
              ? rotation.positions.map((position, i) => ({
                  position,
                  velocity: rotation.velocities[i],
                }))
              : null
          }
          scale={scale}
        />
      )}
    </KeptView>
  );
}
