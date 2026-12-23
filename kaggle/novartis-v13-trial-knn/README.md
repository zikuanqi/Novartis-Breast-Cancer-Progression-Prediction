# V13 trial kNN-smoothed diagnostic probe

Trial-only diagnostic: V13 Peak-072 predictions for trial are blended 85/15 with mean predictions of 20 nearest trial patients in a 20-component PCA of standardized wide clinical fields (PCA fit transductively on registry train + trial test features). Registry predictions set to 0.5 so LB = 0.25 + 0.5*C_trial. Uses no labels of test and no external data beyond the attached public SurvivalPFN model. Not a final submission.
