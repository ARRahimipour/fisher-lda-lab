# FisherLDA Lab — Advanced Research Edition

**Alireza Rahimipour Anaraki**  
Ph.D. Candidate in Computer Engineering – Artificial Intelligence  
Department of Computer Engineering, NT.B, Islamic Azad University, Tehran, Iran  
Email: info@arrahimipour.com  
Website: https://arrahimipour.com

A reproducible graduate-level experimental study of Fisher discriminant analysis. Iris is the primary teaching problem; Wine, Wisconsin Diagnostic Breast Cancer, and synthetic Two Moons probe transfer across data characteristics. No claim of novel algorithm or clinical validity is made.

## Setup (Windows CMD)

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python run.py
python stress_lab.py
python -m unittest discover -s tests -v
```

Python 3.13.5 and exact dependency versions are recorded in `results/manifest.json`. For Linux/macOS use `python3 -m venv .venv` and `source .venv/bin/activate`. All datasets are bundled and also available offline through the installed scikit-learn package; Two Moons is generated deterministically. `python run.py --repeats 5` increases the outer repeats; use `--output results_extended` to preserve shipped results (stress_lab writes to results). Runtime depends on hardware; fit_seconds includes the inner search, not just inference. Do not use timings as a platform-independent speed claim.

## Protocol

- Seed 42; 2 repeats of stratified 5-fold outer CV, 3-fold shuffled stratified inner CV for hyperparameter selection. Balanced accuracy is the selection objective. Every transformation is fit within the pipeline on the appropriate training fold. All models share outer splits. Fixed model families are not tuned on test folds.
- FisherLDA implements scatter matrices, generalized symmetric eigensolver, projection and Gaussian discriminant scores. Adaptive Fisher jointly tunes isotropic shrinkage and retained dimensions. Kernel Fisher is an approximate RBF Nyström feature map (32 landmarks) followed by regularized Fisher LDA, not exact dual KFDA. QDA, logistic, SVM, PCA-LDA and majority are controls. Reference LDA is a numerical oracle rather than an independent competing algorithm.
- Metrics: accuracy, balanced accuracy, macro-F1, ROC AUC (binary or macro OvR), log loss, multiclass Brier (sum over classes), 10-bin top-label expected calibration error. ECE can be deceptively small for uninformative predictors and is noisy with small folds. SVM predicted labels can differ from probability argmax; ECE uses the latter.
- Paired differences in outer balanced accuracy use an approximate corrected repeated-CV t interval and test, with Holm adjustment over four contrasts per dataset. Intervals are pointwise, not simultaneous; results are exploratory, not confirmatory. Zero variance with zero difference is reported as p=1; zero variance with nonzero difference is undefined. Four datasets are insufficient for broad claims. No tuning after the outer evaluation is represented as unbiased.
- Fixed 80/20 split robustness: 20 matched noise draws at each of five Gaussian perturbation levels; scale estimated on training data. Noise is artificial and applied at test time only. Sigma zero repeats are identical, not independent. Separate 100 shuffled-training-label control on Iris. Nuisance dimensions: 20 draws, 0/20/60/120/160 added columns, five shrinkage settings; unregularized rank-deficient cases explicitly skipped, never scored as zero. These are descriptive stress experiments, not external OOD validation.

## Files

- `src/fisher.py`: core estimator, sklearn-compatible, no use of sklearn LDA in the core.
- `run.py`: full nested protocol, probability and numerical audits, charts and raw predictions.
- `stress_lab.py`: singularity/shrinkage ablation and nonlinear decision boundaries.
- `tests/`: numerical and experimental protocol tests.
- `data/`: source CSVs and integer labels; manifest records label names.
- `results/`: outer metrics, tuning selections, split IDs, raw sample predictions, paired tests, stress trials, figures, environment and unit test log.
- `docs/Research_Report.pdf`: English research report.
- `Research_Explorer.ipynb`: notebook for examining the shipped results and fitting a teaching example.

The lecture source is Binder1.pdf, PDF pp. 326–339 (Feature Extraction, slides 27–40, Sharif University of Technology, Soleymani). The lecture's two-class Fisher objective is extended here to multiclass scatter, Gaussian classification and shrinkage. See the report for references, assumptions and limitations.
