# V13 trial quantile-alignment diagnostic probe

Trial-only diagnostic: for hidden trial rows (n_te1>=60), align each continuous wide clinical feature (115 clinical_fields with >10 unique values in registry train) to the registry-train marginal quantile distribution via its within-trial percentile rank. Other models/components use their original raw features. Registry predictions set to 0.5, so LB = 0.25 + 0.5*C_trial. Uses only test features, no labels or external data. Not a final submission.
