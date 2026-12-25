// Frame-rate statistics from the times at which frames were presented.

/**
 * Splits [start, end] into one-second windows. The rate of a window is the number of its frames
 * divided by the time from the last frame before it to its own last frame, so it is not rounded to
 * whole frames; a window without frames counts as 0. Times are in milliseconds, ascending.
 */
export function windowRates(times, start, end) {
  const rates = [];
  let index = 0;
  let previous = start;
  for (let from = start; from + 1000 <= end; from += 1000) {
    let count = 0;
    let last = previous;
    for (; index < times.length && times[index] <= from + 1000; index++) {
      if (times[index] <= start) continue;
      count++;
      last = times[index];
    }
    rates.push(count ? (count * 1000) / Math.max(last - previous, 1) : 0);
    previous = last;
  }
  return rates;
}

/** Linear interpolation between closest ranks; `fraction` 0.5 is the median. */
export function percentile(values, fraction) {
  const sorted = [...values].sort((a, b) => a - b);
  const rank = (sorted.length - 1) * fraction;
  const low = Math.floor(rank);
  return sorted[low] + (sorted[Math.ceil(rank)] - sorted[low]) * (rank - low);
}

/**
 * The animation that an action at `from` starts. A guest draws nothing while its picture stands
 * still, so only the time between the first and the last frame before `to` counts.
 */
export function transition(times, from, to) {
  const own = times.filter((time) => time > from && time <= to);
  const length = own.length > 1 ? own.at(-1) - own[0] : 0;
  const gaps = own.slice(1).map((time, i) => time - own[i]);
  return {
    frames: own.length,
    waitMs: own.length ? own[0] - from : null,
    rate: length ? ((own.length - 1) * 1000) / length : 0,
    longestGapMs: Math.max(0, ...gaps),
  };
}

export function summarize(times, start, end) {
  const rates = windowRates(times, start, end);
  let longestGap = 0;
  let previous = start;
  for (const time of [...times, end]) {
    longestGap = Math.max(longestGap, time - previous);
    previous = time;
  }
  return {
    seconds: (end - start) / 1000,
    frames: times.length,
    median: percentile(rates, 0.5),
    p5: percentile(rates, 0.05),
    minimum: Math.min(...rates),
    longestGapMs: longestGap,
    rates,
  };
}
