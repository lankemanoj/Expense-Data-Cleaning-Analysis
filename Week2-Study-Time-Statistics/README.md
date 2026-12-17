# Week 2 – Mathematics & Statistics for Machine Learning: Study-time Statistics

This project implements the Week 2 practical task using eight daily study-hour values and paired quiz marks.

## Files
- `study_hours.csv`: eight paired observations.
- `study_time_analysis.py`: main analysis and output generation.
- `CALCULATION_STEPS.md`: formulas, calculated values and interpretations.
- `walkthrough_reproduction/`: separate gradient-descent example and its recorded output. The screenshots provided for this task do not show the Sheet 3 walkthrough's exact supplied inputs; compare this example with Sheet 3 and replace its inputs if they differ.
- `test_study_time_analysis.py`: normal and boundary-case tests.
- `outputs/analysis_output.txt`: actual numerical output.
- `outputs/gradient_descent_loss.svg`: loss-versus-iteration plot.
- `outputs/outlier_comparison.csv`: outlier comparison.
- `outputs/test_results.txt`: test evidence.

## Run on Windows
```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python study_time_analysis.py
python -m unittest -v test_study_time_analysis.py
python walkthrough_reproduction\walkthrough_gradient_descent.py
```

## Run on macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python study_time_analysis.py
python -m unittest -v test_study_time_analysis.py
python walkthrough_reproduction/walkthrough_gradient_descent.py
```

## Conventions
Population variance and standard deviation use ddof=0 (divide by N); sample variance and standard deviation use ddof=1 (divide by N-1). Covariance is sample covariance. Correlation is Pearson correlation and is undefined if either vector has zero standard deviation. Gradient descent standardizes both variables and uses MSE loss. The main independent task compares learning rates 0.01 and 0.1 over 200 iterations.

## Data provenance
Self-created synthetic data; no external dataset or personal study records.

## Observations and limitations
The mean and variance change substantially under the 25.0-hour outlier while the median stays constant. The constant-vector test has zero standard deviation, so correlation is undefined and is handled explicitly. Correlation indicates association, not causation. The sample is small and fictional. The exact Sheet 3 walkthrough inputs must be checked against the original walkthrough sheet before claiming an exact reproduction.
