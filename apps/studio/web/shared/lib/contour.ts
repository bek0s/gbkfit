// The contour of a map at a level, e.g. at half the peak. The result is the path of an svg in the
// pixels of the map, with x to the right and y down from the top row, as MapView draws the map. The
// contour is found by marching squares: the corners of a square are the centres of four
// neighbouring pixels, and the contour crosses a side of the square where the level lies between
// the values at the two ends of the side, by linear interpolation.
export function contourPath(values: number[][], level: number): string {
  const ny = values.length;
  const nx = values[0]?.length ?? 0;
  const at = (i: number, j: number) => values[j]?.[i] ?? 0;
  // The point between the centres of two pixels where the interpolated value is at the level
  const cross = (i0: number, j0: number, i1: number, j1: number) => {
    const [v0, v1] = [at(i0, j0), at(i1, j1)];
    const t = (level - v0) / (v1 - v0);
    return [i0 + t * (i1 - i0) + 0.5, ny - 0.5 - (j0 + t * (j1 - j0))];
  };
  const parts: string[] = [];
  const segment = (a: number[], b: number[]) =>
    parts.push(`M${a[0].toFixed(3)} ${a[1].toFixed(3)}L${b[0].toFixed(3)} ${b[1].toFixed(3)}`);
  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      // The corners, in order around the square
      const corners: [number, number][] = [
        [i, j],
        [i + 1, j],
        [i + 1, j + 1],
        [i, j + 1],
      ];
      const crossings: number[][] = [];
      for (let k = 0; k < 4; k++) {
        const [p, q] = [corners[k], corners[(k + 1) % 4]];
        if (at(...p) >= level !== at(...q) >= level) crossings.push(cross(...p, ...q));
      }
      if (crossings.length === 2) segment(crossings[0], crossings[1]);
      else if (crossings.length === 4) {
        // A saddle: two opposite corners are high and the other two are low. The mean of the four
        // corners decides which corners the contour cuts off. If the mean is on the same side of
        // the level as the first corner, the contour cuts off the second and the fourth. Otherwise
        // it cuts off the first and the third.
        const centre = (at(i, j) + at(i + 1, j) + at(i + 1, j + 1) + at(i, j + 1)) / 4;
        const joined = centre >= level === at(i, j) >= level;
        segment(crossings[0], crossings[joined ? 1 : 3]);
        segment(crossings[2], crossings[joined ? 3 : 1]);
      }
    }
  }
  return parts.join('');
}

// The width of a profile at a level, e.g. at half its peak (the FWHM). `from` and `to` are the
// places on either side of the peak where the profile falls below the level, in pixels, where a
// whole number is the centre of a pixel. `level` is in the units in which the profile is drawn,
// e.g. its logarithm.
export type Width = { level: number; from: number; to: number };

// The places on either side of the peak where a profile falls below a level, by linear
// interpolation between the centres of the pixels; null if the peak is below the level
export function widthAt(values: (number | null)[], level: number): [number, number] | null {
  const at = (i: number) => values[i] ?? -Infinity;
  let top = 0;
  values.forEach((_, i) => at(i) > at(top) && (top = i));
  if (!(at(top) >= level)) return null;
  // The place where the profile crosses the level, between a pixel at or above the level and a
  // neighbour below it. If the neighbour's value is not known, the crossing is at the pixel itself.
  const cross = (i: number, next: number) =>
    at(next) === -Infinity ? i : i + ((at(i) - level) / (at(i) - at(next))) * (next - i);
  let [from, to] = [top, top];
  while (from > 0 && at(from - 1) >= level) from--;
  while (to < values.length - 1 && at(to + 1) >= level) to++;
  return [from > 0 ? cross(from, from - 1) : from, to < values.length - 1 ? cross(to, to + 1) : to];
}
