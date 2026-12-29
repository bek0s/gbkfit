import type { Options } from '@/entities/library/schema';
import { usePsfView } from '@/shared/api/queries';
import { readable, significant } from '@/shared/lib/format';
import { Fact } from '@/shared/ui/sheet/Row';
import { Section } from '@/shared/ui/sheet/Section';
import { pairOf, type Step } from './drawnOn';

// The resolution of a PSF: its widths along its axes, and the area of its beam
export function PsfResolution({
  project,
  options,
  step,
}: {
  project: string;
  options: Options;
  step: Step;
}) {
  const psf = usePsfView(project, options, pairOf(step)).data;
  const [major, minor, angle] = psf?.axes ?? [];
  return (
    <Section id="psf-resolution" title="Resolution">
      <Fact label="FWHM" about="The full width at half maximum, along the major and the minor axes">
        {psf === undefined
          ? '—'
          : major === undefined || minor === undefined
            ? 'none (a point)'
            : angle == null
              ? `${significant(major, 3)}″, round`
              : `${significant(major, 3)}″ × ${significant(minor, 3)}″`}
      </Fact>
      {angle != null && (
        <Fact
          label="Major axis"
          about="The position angle of the major axis"
        >{`${readable(angle, 3)}°, east of north`}</Fact>
      )}
      <Fact
        label="Beam area"
        about="The area under the PSF when its peak is 1 (its solid angle): it converts data in Jy/beam, as radio data are, to flux per arcsec²"
      >
        {psf === undefined
          ? '—'
          : psf.beam_area === null
            ? 'none'
            : `${significant(psf.beam_area, 4)} arcsec²`}
      </Fact>
    </Section>
  );
}
