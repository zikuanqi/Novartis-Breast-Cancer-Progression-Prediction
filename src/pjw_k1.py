# Compact clinical feature subsets from goodpjw2008's public notebook
# "Novartis BC | Two-Study Survival Blend | LB 0.71" (see references/ATTRIBUTION.md).
K1 = ["p_age", "p_premeno", "p_denovo", "p_stageinit_na", "p_logdx", "p_meta", "p_loc"] + [f"p_metaloc{k}" for k in range(1, 7)] + \
     ["p_nmeta", "p_rec1", "p_rec2", "p_rec3", "p_grade", "p_ther1", "p_ther3",
      "m_n", "m_reas_prog", "m_resp4", "m_set3", "x_med_end_r1", "x_med_start_r1", "x_med_first_r1", "x_rad_end_r1", "x_sur_r1",
      "x_dx_recur_r1", "x_prog_end_r1", "x_adj_end_r1", "x_cls5_end_r1", "e_ECOG_base", "e_ECOG_last", "e_ECOG_max"]
H7 = (180, 250, 350, 450, 600, 800, 1100)
B = ["b_recent_or_ongoing", "b_recent_6m", "b_prog_1y", "b_adv", "b_adv_or_prog"]
K2 = K1 + B
MEAS = ["v_PP_mean", "v_SYSBP_mean", "v_HRTRATE_mean", "v_BMI_mean", "v_wpct", "g_RRINTERV_mean", "g_QTCFTIME_mean",
        "g_QTINTERV_chg", "q_SCORE1_mean", "q_SCORE2_mean", "q_SCORE3_mean", "q_SCORE4_mean", "q_SCORE5_mean", "e_ECOG_mean"]
MEAS_S = ["v_PP_mean", "v_HRTRATE_mean", "v_wpct", "g_RRINTERV_mean", "q_SCORE1_mean", "q_SCORE2_mean", "q_SCORE5_mean"]
