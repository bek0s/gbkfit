import type { PsfView } from '@/shared/api/contract';
import { readable, significant } from '@/shared/lib/format';
import { Fact } from '@/shared/ui/sheet/Row';
import { Section } from '@/shared/ui/sheet/Section';

// The resolution of a PSF: its widths along its axes, and the area of its beam
// (undefined: it is not known yet)
export function PsfResolution({ psf }: { psf: PsfView | undefined }) {
  const width = psf?.width ?? null;
  const angle = width?.position_angle ?? null;
  return (
    <Section id="psf-resolution" title="Resolution">
      <Fact label="FWHM" about="The full width at half maximum, along the major and the minor axes">
        {psf === undefined
          ? '—'
          : width === null
            ? 'none (a point)'
            : angle === null
              ? `${significant(width.fwhm_major, 3)}″, round`
              : `${significant(width.fwhm_major, 3)}″ × ${significant(width.fwhm_minor, 3)}″`}
      </Fact>
      {angle !== null && (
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
