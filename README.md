# Drift-adaptive quantum reservoir computing: simulation code

Python code (NumPy, no quantum SDK) behind the results in the paper.

| File | Produces |
| --- | --- |
| `drift_adaptive_qrc_library.py` | Shared code: 5-qubit density-matrix reservoir, amplitude damping, NARMA-5 and Mackey-Glass data, ridge readout, echo state network |
| `1_run_synthetic_drift.py` | Tables 2 and 3, figure 1, memory capacity, echo state network reference (about 2 minutes) |
| `2_run_real_drift.py` | Table 4 and figure 2, using recorded IBM T1 values (about 7 minutes) |
| `3_make_figures_and_tables.py` | `fig1.pdf`, `fig2.pdf` and the LaTeX table rows, from the saved results |
| `hardware_test_plan/` | Feasibility simulation for the proposed IBM hardware test. Not in the paper |
| `results/` | Saved results for every reservoir |

## Run

    python -m pip install -r requirements.txt
    python 1_run_synthetic_drift.py

Script 2 needs the T1 records from Hugging Face, `phanerozoic/qiskit-calibration-drift` (CC-BY-4.0). Download `data/train-00000-of-00001.parquet`, then:

    python 2_run_real_drift.py train-00000-of-00001.parquet
    python 3_make_figures_and_tables.py

The dataset is updated over time. The version used was downloaded on 26 December 2026, SHA-256:
`be9ef8fa821f8622ec5b1209c91aac2114fe0e2493cc455230f086670c2ca3af`

Some T1 values in the file are in seconds although labelled `us`. Script 2 converts values below 0.01 from seconds.

The hardware plan check was run on older records from another repository, which states no licence:

    git clone https://github.com/HUANG-KUAN-HSIANG/IBM_quatum_hardware_calibration_data ibm_data
    git -C ibm_data checkout 6cbaf2fdeef8b41deaad0fc36f31a6c503e75636
    cd hardware_test_plan
    python hw_confirm.py ../ibm_data

Running a script overwrites its file in `results/`. Random seeds are fixed. Small last-digit differences are possible with other NumPy versions.

## Names used in the code

`static` = unchanged readout; `offset` = offset correction; `rls1`, `rls10`, `rls50` = recursive least squares every 1, 10 or 50 steps; `per500` = periodic retraining; `calib` = varied-damping training; `nodrift` = no-drift reference.

This code was written by Claude (Anthropic). Check it before relying on it.
