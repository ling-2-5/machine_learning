# Part II offline analysis

From the extracted folder, use Python 3 to run the analysis. On Windows,
use `python` in the commands below if that is your Python 3 command.

```bash
python3 check_analysis.py
python3 analyze_results.py booking-run/scores > analysis.json
python3 inspect_trajectory.py training
python3 inspect_trajectory.py math QUESTION_ID --draw 0
python3 inspect_trajectory.py ifeval PROMPT_ID --draw 0
```

Complete the two TODOs in `analysis_exercises.py` before running the checks.
The first training trajectory is displayed by default. Give its question ID
after `training` to inspect another. The `math` and `ifeval` viewers take a
question or prompt ID from the score files and a draw number from 0 to 3.

