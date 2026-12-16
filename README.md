# Paper 4: complete code

Paper: "Vehicle-level explanation shows that adaptive signal control shifts emissions from stopping to passing vehicles and guides a stop-avoiding controller" (Scientific Reports, revision 2026-12).

This folder holds all the code behind the paper. It covers the simulation models, every controller, the vehicle-level decomposition and explanation models, the revision reruns and analyses, the figures and the manuscript build. The data (SinD) are not included; they come from the SinD release under its own licence.

## Folders

| Folder | What it holds |
|---|---|
| `01_simulation_core/` | Loading SinD, building the SUMO networks and demand from the drone trajectories, running SUMO, the emission model (NeuralMOVES CO2) and vehicle KPIs (`dtv2_core.py`, `dtv2_sumo.py`), the TraCI helpers and features (`dtv3_traci.py`, `dtv3_features.py`). |
| `02_controllers/` | Actuated reference and the rollout set-up (`twin_rollout_*_v3.py`, `twin_mpc_v3.py`), Max-Pressure (`twin_maxpressure_v3.py`), the PPO agents (`twin_rl_v3.py`, `twin_rl_long_v3.py`), SAMP (`samp_run.py`), Advanced-MP (`advmp_run.py`), the random-hold null controller (`null_controller_run.py`), and the PressLight-style deep Q-learning baseline added in the revision (`presslight_dqn.py`, `presslight_train_eval.py`). |
| `03_explanation_analysis/` | Paired vehicle-level data, the stopper / non-stopper decomposition, explanation models (EBM, gradient boosting, SHAP), the status-gated additive model (SGA), placebo, null and leakage checks (`xai_*.py`). |
| `04_revision_reruns_and_analyses/` | The revision reruns (ten seeds, demand scaling, SAMP ablations, detector errors: `p4rev_*.py`) and every analysis cell of the revision (`revision_analysis_cells.py`). |
| `05_figures/` | Scripts for all figures; `revision/` has the revised versions (larger fonts, greyscale-safe line styles). |
| `06_manuscript_build/` | Manuscript source (`paper4_rev.md`, `references_rev.bib`), the Word build (`build_rev.sh`, `restyle4.py`), the highlighted-version diff (`make_highlighted.py`) and the response / change log / checklist builders. |
| `07_protocols/` | The pre-specified protocols with their SHA-256 hashes and the recorded deviations, plus the PressLight protocol of the revision. |
| `08_selected_settings/` | Settings chosen on the calibration recordings before the held-out test (Max-Pressure, SAMP, Advanced-MP, PPO, PressLight). |

## Order of a full run

1. Simulation inputs: `01_simulation_core` builds the networks and demand of the SinD recordings used in the paper: 16 calibration recordings and 39 held-out recordings.
2. Controllers: for each controller, the calibration step selects its setting, then the held-out step runs once on the 39 held-out recordings with seeds 0, 1 and 2 (`python3 samp_run.py calibration` then `heldout`; the same pattern holds for the other scripts). The PressLight-style agent: `python3 presslight_train_eval.py train`, then `select`, then `heldout`.
3. Explanation: `03_explanation_analysis/xai_pipeline.py` builds the paired vehicle data and runs the decomposition and explanation models.
4. Revision: `04_revision_reruns_and_analyses/p4rev_batch.py` runs the reruns; `revision_analysis_cells.py` holds the analyses in the order they were run; `presslight_analysis.py` decomposes the held-out run of the PressLight-style agent; `sumo_identity_check.py` reruns the 117 held-out actuated runs with SUMO 1.28.0 and compares them with the SUMO 1.29.0 reruns.
5. Figures and manuscript: `05_figures`, then `06_manuscript_build/build_all_manuscripts.sh`.

## Software

Python 3.11 to 3.13 with numpy, pandas, scipy, scikit-learn, lightgbm, catboost, xgboost, interpret, shap, joblib, pyarrow, stable-baselines3 and gymnasium (PPO only), and neuralmoves. SUMO: the primary runs and the PressLight-style agent used SUMO 1.28.0 (eclipse-sumo, traci and sumolib 1.28.0; the stored networks carry the header of netconvert 1.28.0), and the ten-seed and sensitivity reruns used SUMO 1.29.0. The 117 held-out actuated runs of seeds 0 to 2 are identical vehicle by vehicle under both versions (38,052 vehicles; `sumo_identity_check.py`). The PressLight-style agent and its selection use only numpy (no deep-learning library). The manuscript build needs pandoc, python-docx, fontTools and LibreOffice.

## Paths

The scripts were run in the project folder and use its absolute paths (`/mnt/project-files/thesis/...`; the revision reruns also use `rev/sim` and `rev/rl` in the analysis work folder). To run elsewhere, put the folders on `sys.path` (or `PYTHONPATH`) and replace `/mnt/project-files/thesis` with the local copy of the project.

## Checks done on this folder

- Every `.py` file compiles (68 of 68, `python3 -m py_compile`).
- Every local import of every script resolves to a file in this folder. The only import that is not a local file is `sumo` in `01_simulation_core/dtv2_sumo.py`, which is the eclipse-sumo pip package; it sits inside a `try` and falls back to the `SUMO_HOME` environment variable when the package is absent.
- No keys, tokens or passwords are in the files. The only e-mail addresses are the authors' institutional addresses in the title block of the manuscript source (`06_manuscript_build/paper4_rev.md`), as printed in the paper.
- `08_selected_settings/presslight_ckpt_225000.npz` holds the weights of the selected PressLight-style agent (load with `numpy.load`, arrays `arr_0` to `arr_5`).
