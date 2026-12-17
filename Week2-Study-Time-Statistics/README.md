# Week 2 – Mathematics & Statistics for Machine Learning: Study-time Statistics

This project completes the Week 2 independent practical task and reproduces the supplied Hands-On Code Walkthrough in a separate folder.

## Project contents
- study_hours.csv: eight paired study-hour and quiz-mark observations.
- study_time_analysis.py: descriptive statistics, vector operations, covariance/correlation, gradient descent, outlier test, constant-vector test, and loss plot.
- CALCULATION_STEPS.md: formulas, worked values, and interpretations.
- requirements.txt: NumPy and Matplotlib dependencies.
- test_study_time_analysis.py: normal and boundary-case tests.
- outputs/analysis_output.txt: actual analysis output.
- outputs/gradient_descent_loss.svg: loss-versus-iteration graph for learning rates 0.01 and 0.1.
- outputs/outlier_comparison.csv: original and outlier statistics.
- outputs/test_results.txt: test run evidence.
- walkthrough_reproduction/: verified reproduction of the examples visible in the supplied Hands-On Code Walkthrough video, including the supplied inputs, update equations, captured outputs and three-rate comparison. See WALKTHROUGH_VERIFICATION.md.

## Run on Windows
```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python study_time_analysis.py
python -m unittest -v test_study_time_analysis.py
python walkthrough_reproduction\lesson.py
python walkthrough_reproduction\learn_one_weight.py
python walkthrough_reproduction\learning_rate_comparison.py
```

## Run on macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python study_time_analysis.py
python -m unittest -v test_study_time_analysis.py
python walkthrough_reproduction/lesson.py
python walkthrough_reproduction/learn_one_weight.py
python walkthrough_reproduction/learning_rate_comparison.py
```

## Statistical conventions
Population variance and standard deviation use ddof=0 (divide by N); sample variance and standard deviation use ddof=1 (divide by N-1). Covariance is sample covariance. Correlation is Pearson correlation and is undefined when either vector has zero standard deviation; the program handles this without division by zero. The independent-task gradient descent standardizes study hours and quiz marks and uses MSE loss.

## Dataset provenance
The eight paired observations are a self-created synthetic dataset. No external dataset or personal study records are used.

## Key observations
- Mean study time is 2.8125 hours and median is 2.75 hours.
- Pearson correlation is approximately 0.994997 for this small synthetic paired dataset; correlation does not establish causation.
- Replacing 5.0 with 25.0 raises the mean from 2.8125 to 5.3125 and population variance from 1.5586 to 56.2461, while the median remains 2.75.
- If the unit is hours per day, 25 hours is impossible within a 24-hour day. Flag it and check for a data-entry error or unit mismatch before deciding whether to exclude it. If the unit were weekly hours, it could be plausible.
- A constant vector has zero standard deviation, so Pearson correlation is undefined; the code reports this explicitly.
- In this run, learning rate 0.1 reaches a slightly lower final MSE than 0.01 after 200 iterations.

## Limitations
The dataset is small and fictional. Gradient-descent results depend on scaling, initialization, learning rate, and iteration count. Correlation indicates association, not causation.
