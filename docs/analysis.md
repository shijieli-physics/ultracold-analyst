# Analysis conventions

## Coordinates

Choose one event format per run. The TXT reader accepts alternative column orders. The NumPy reader expects (t, x, y) and disables pickle loading. The code sorts each shot by arrival time, then rotates the spatial coordinates using the angle shown in degrees.

$$
u=x\cos\theta+y\sin\theta,\qquad v=-x\sin\theta+y\cos\theta.
$$

The t, u and v selection intervals include the lower limit and exclude the upper one. Internal time and length values are in seconds and metres. The interface converts them to the units printed on each field.

## Pair counts

A pair passes when its positive time separation is strictly greater than the cutoff and strictly less than the time window. Absolute differences in u and v must lie within their respective windows. The histogram uses half-open bins along the chosen axis. The right endpoint of the histogram is excluded.

For bin $j$, let $S_j$ be the same-shot count, $M_j$ the mixed-shot count and $N_i$ the number of selected events in shot $i$. The weight exponent $k$ is a user setting.

$$
g^{(2)}_j = \frac{S_j}{M_j}
\frac{\sum_{(i,l)\in\mathcal P}(N_iN_l)^{k/2}}{\sum_i N_i^k}.
$$

The set $\mathcal P$ contains both orderings of each distinct pair of shots in the same mixing group. Files are sorted by decreasing size, breaking ties by filename. Groups contain ten shots by default, with a final singleton merged into the preceding group. If the grouped reference has no coincidences anywhere or its weight is invalid, the processor retries with all shots in one group. A zero denominator in an individual bin leaves that bin undefined. The CSV represents undefined values as empty fields.

The plotted error uses scatter in weighted same-shot counts with the mixed denominator held fixed. The separate CSV column `g2_error_jackknife` uses leave-one-shot-out estimates, including changes to the denominator within the existing groups. It is unavailable for fewer than three shots or the blocked global fallback. Neither estimate corrects for source drift or detector response.

## Reproduce the control

The fixed seed is 72. The generator draws independent uniform positions over a 10 mm square. Base arrival times span 295–305 ms. The control shifts the partner index by 100 shots so the original pair members also fall in distinct ten-shot mixing groups. The example uses 290–310 ms, ±6 mm in both transverse axes, a 200 µs time window, 11 mm spatial windows, zero cutoff, 20 bins, zero rotation and $k=1$.

```python
from ultracold_analyst.demo import analyze

if __name__ == "__main__":
    histograms, delay_s, g2, jackknife = analyze("example-shots/paired")
    print(delay_s[0], g2[0], jackknife[0])
```

When using multiprocessing in a standalone script, put the analysis call inside an `if __name__ == "__main__":` block.

## Reproducibility

The sidecar hashes input files when you export. Keep the files unchanged between processing and export. The file list and analysis settings let you check which shots and selection windows contributed.

## Model limits

XYProcessor divides the total histogram by the number of shots that pass its peak-flux threshold and by the relevant bin widths. The transverse map also divides by the duration of the selected arrival window. Spatial temperature fits assume ballistic expansion and negligible initial size. The thermal-cloud extrapolation estimates how many detected events would fall on an unbounded plane under the assumed centred Gaussian profile.

ODSimulator uses a scalar two-level optical potential for metastable helium with two 1550 nm beams. FFCalculator assumes an ideal thermal gas in a harmonic trap. Its predicted contrast and inferred atom number depend on the input model and efficiency. The example timing pairs do not constitute a thermal cloud for testing those models.
