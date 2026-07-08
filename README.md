# TaTGL demo

This folder provides compact MATLAB demos for the TaTGL method on labeled and no-label multi-omics cancer subtype datasets.

## Contents

- `demo_tatgl.m`: runs both demos.
- `demo_labeled.m`: labeled clustering demo on `BRCA_M`.
- `demo_nolabel.m`: no-label survival demo on `BIC`.
- `TaTGL.m`, `TPGL.m`, `TCCD.m`: core model components.
- `MVGTL/`: tensor graph learning functions.
- `CalcMeasures/`: clustering evaluation function.
- `external/MatSurv/`: log-rank survival evaluation function.
- `Subfunction/`: utility functions.
- `data/`: example multi-omics datasets.

## Requirements

- MATLAB.
- Statistics and Machine Learning Toolbox for `kmeans`.

## Run

Start MATLAB, change to this folder, and run:

```matlab
demo_tatgl
```

To run only the labeled clustering demo:

```matlab
demo_labeled
```

To run only the no-label survival demo:

```matlab
demo_nolabel
```

## Output

The script creates a `results/` folder containing:

- `BRCA_M_TaTGL_labeled_result.mat` and `TaTGL_labeled_summary.csv`.
- `BIC_TaTGL_survival_result.mat` and `TaTGL_survival_summary.csv`.

The default labeled demo reports ACC, NMI, and Purity for `BRCA_M`. The default no-label demo reports the log-rank p-value for `BIC`.

Expected default results:

- `BRCA_M`: ACC = 0.65143, NMI = 0.29998, Purity = 0.66400.
- `BIC`: log-rank p-value = 8.1869e-07.
