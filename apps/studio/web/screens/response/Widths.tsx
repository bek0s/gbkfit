import { grouped, significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { Fact } from '@/shared/ui/sheet/Row';

// The speed of light (km/s)
const LIGHT = 299792.458;

// The FWHM of a Gaussian divided by its σ
const FWHM_OF_SIGMA = 2 * Math.sqrt(2 * Math.log(2));

// The width of an LSF in rows: the FWHM, the σ of a Gaussian with this FWHM and, if the width is a
// velocity, the resolving power. The rows are there before their values are known, so that nothing
// moves when the values arrive.
export function Widths({
  lsf,
  isVelocity,
  why = null,
}: {
  lsf: { fwhm: number | null; unit: string } | undefined;
  isVelocity: boolean;
  // Why the width is not known. The text is shown in place of the FWHM.
  why?: string | null;
}) {
  const fwhm = why === null ? (lsf?.fwhm ?? null) : null;
  const inUnit = (width: number) => `${significant(width, 3)} ${unitText(lsf?.unit)}`;
  return (
    <>
      <Fact label="FWHM" about="The full width at half maximum">
        {why ??
          (lsf === undefined ? '—' : fwhm === null ? 'narrower than a channel' : inUnit(fwhm))}
      </Fact>
      <Fact label="σ" about="The σ of a Gaussian of the same FWHM">
        {fwhm === null ? '—' : inUnit(fwhm / FWHM_OF_SIGMA)}
      </Fact>
      {isVelocity && (
        <Fact label="R" about="The resolving power of a spectrograph of this LSF: λ/Δλ = c/FWHM">
          {fwhm === null ? '—' : grouped(LIGHT / fwhm)}
        </Fact>
      )}
    </>
  );
}
