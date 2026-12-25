# Workload datasets

## Fast sanity option: digits

The frozen `scikit-learn load_digits` split remains the built-in quick software test. It is small, local, and useful for contract, selection, and dashboard tests. It is not presented as a realistic sensor workload.

## More representative option: UCI HAR

The optional Human Activity Recognition Using Smartphones workload uses the official subject-separated UCI train/test split. The public data contains 10,299 windows, 561 engineered features per 2.56-second window from 50 Hz accelerometer/gyroscope signals, six activity classes, and subject IDs. It is a more realistic mobile/edge sensor workload, though it is still not a defense-domain dataset.

Dataset: [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones), DOI [10.24432/C54S4K](https://doi.org/10.24432/C54S4K). The dataset is CC BY 4.0; cite Reyes-Ortiz et al. and retain attribution.

Run from the project root:

```powershell
..\.venv\Scripts\python.exe scripts/run_har_workload.py --download
```

The script downloads the official archive (about 58 MB) into ignored `data/uci_har/`, validates feature/label/subject shapes and values, trains a reproducible compact scikit-learn MLP, measures single-window inference latency on the current host, and writes JSON under `results/workloads/`. It retains the official participant train/test split and does not mix subjects across those provided partitions. If data is already extracted, point to its directory:

```powershell
..\.venv\Scripts\python.exe scripts/run_har_workload.py --data-dir .\data\uci_har\UCI HAR Dataset
```

The raw dataset is not bundled with this project. Do not describe UCI HAR results as defense validation. Runtime latency is measured on the host where run; energy is explicitly unavailable until meter evidence is supplied.

## Physical meter log format

See `docs/HARDWARE_EVIDENCE.md` for Raspberry Pi commands and the external meter CSV schema. Store raw meter files in ignored `results/physical_energy/raw/` and preserve the generated JSON evidence beside the run. Do not commit private or unreviewed sensor data.
