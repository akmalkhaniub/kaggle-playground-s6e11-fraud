# Controlled prediction-representation experiment

Prepared 2026-11-24. Kernel: https://www.kaggle.com/code/akmalshahbaz/s6e11-controlled-probability-stack

The 22-model pool is frozen to the existing full-stack report. Compare the existing rank-logit recipe with native model scores and rank-plus-native scores. Some upstream learners export margins rather than probabilities; native scores preserve those values. Candidate scaling is fit within each meta-training fold. C is fixed at 0.2, though scaling changes its effective regularization relative to the unscaled baseline.

Select the candidate representation using seed 17; confirm on seeds 19 and 23. Submit only if selection improves, both confirmation differences are positive, and their mean is at least 0.00002 AUC. This is an operational screening threshold, not a significance test. Existing OOF predictions and historical model selection reuse these labels; this is not fully nested base-model validation or independent holdout data.

Version 1 failed its input-range check because model outputs mix probabilities and margins. Version 2 corrects this by preserving native scores and reports input hashes. No leaderboard improvement is claimed until an accepted submission is scored. Keep submission 58262595 (0.95224) as the best verified baseline.
