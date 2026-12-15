# bci-replay

Aggregate EEG replay data and verification scripts. Requires Python 3.10+ and NumPy 1.22+.

~~~sh
python3 -B verify.py
~~~

Run from the repository root. The script checks file hashes, runs the source-matched sampling example and recomputes statistics from grouped counts and repeat means. It runs offline on a CPU.

## Data

- [Stieger2021](https://doi.org/10.6084/m9.figshare.13123148.v1) by J. Stieger and [SHU-MI](https://doi.org/10.6084/m9.figshare.19228725.v1) by J. Ma, B. Yang and W. Qiu. Both source datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The files in data/ contain derived counts, weights and aggregate estimates. Registered and whole-archive accuracies use fractions. Other accuracy levels use percentages and differences use percentage points. Log probabilities use nats.

## Software

Software by Yiming Shen, Xinmin Chu and David Degras. The [MIT license](LICENSE) covers the software and its documentation. No separate license is granted for the derived data.
