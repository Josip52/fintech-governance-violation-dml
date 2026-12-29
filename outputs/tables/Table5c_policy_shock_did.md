| Stage | Policy Shock | Outcome | Learner | Coef (SE) | t/z | p-val | N | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FirstStage_Policy_to_D_CityFE | AI_Pilot_Post | D_log_total | LightGBM | +0.2280** (0.1107) | +2.06 | 0.0394 | 4301 | R2_l=0.2878, R2_m=0.1687 |
| FirstStage_Policy_to_D_CityFE | AI_Pilot_Post | D_mda_log | LightGBM | +0.1899* (0.1011) | +1.88 | 0.0604 | 4286 | R2_l=0.2654, R2_m=0.1702 |
| ReducedForm_DML_DID_CityFE | AI_Pilot_Post | Y_any_t1 | LightGBM | -0.0197 (0.0217) | -0.91 | 0.3641 | 4301 | R2_l=0.1291, R2_m=0.1861 |
| ReducedForm_DML_DID_CityFE | AI_Pilot_Post | Y_any_t1 | RandomForest | -0.0235 (0.0180) | -1.31 | 0.1916 | 4301 | R2_l=0.1014, R2_m=0.2028 |
| ReducedForm_DML_DID_CityFE | AI_Pilot_Post | Y_any_t1 | Lasso | -0.0056 (0.0203) | -0.28 | 0.7814 | 4301 | R2_l=0.117, R2_m=0.2078 |
| ReducedForm_DML_DID_CityFE | AI_Pilot_Post | Y_sanction_t1 | LightGBM | -0.0153 (0.0160) | -0.96 | 0.3388 | 4301 | R2_l=0.0608, R2_m=0.1861 |
| ReducedForm_DML_DID_CityFE | AI_Pilot_Post | Y_inquiry_t1 | LightGBM | +0.0002 (0.0133) | +0.02 | 0.9859 | 4301 | R2_l=0.1599, R2_m=0.1861 |
| ReducedForm_DML_DID_CityFE | AI_Pilot_Post | Y_count_log_t1 | LightGBM | -0.0101 (0.0198) | -0.51 | 0.6118 | 4301 | R2_l=0.1667, R2_m=0.1861 |
| ReducedForm_TWFE_CityCluster | AI_Pilot_Post | Y_any_t1 | TWFE_CityCluster | +0.0183 (0.0319) | +0.57 | 0.5656 | 4301 | R2_l=NA, R2_m=NA |
| ReducedForm_StackedDID_CityCluster | AI_Pilot_Post | Y_any_t1 | StackedDID_CityCluster | +0.0145 (0.0392) | +0.37 | 0.7111 | 5570 | R2_l=NA, R2_m=NA |
| Policy_PLIV_CityFE | AI_Pilot_Post | Y_any_t1 | LightGBM | -0.0440 (0.0794) | -0.55 | 0.5796 | 4301 | FS_F=4.66 |
| FirstStage_Policy_to_D_CityFE | Sandbox_Pilot_Post | D_log_total | LightGBM | +0.2673** (0.1079) | +2.48 | 0.0133 | 4301 | R2_l=0.2878, R2_m=0.3591 |
| FirstStage_Policy_to_D_CityFE | Sandbox_Pilot_Post | D_mda_log | LightGBM | +0.2142** (0.1002) | +2.14 | 0.0326 | 4286 | R2_l=0.2654, R2_m=0.3592 |
| ReducedForm_DML_DID_CityFE | Sandbox_Pilot_Post | Y_any_t1 | LightGBM | -0.0240 (0.0274) | -0.88 | 0.3815 | 4301 | R2_l=0.1291, R2_m=0.3588 |
| ReducedForm_DML_DID_CityFE | Sandbox_Pilot_Post | Y_any_t1 | RandomForest | -0.0378 (0.0246) | -1.54 | 0.1241 | 4301 | R2_l=0.1014, R2_m=0.294 |
| ReducedForm_DML_DID_CityFE | Sandbox_Pilot_Post | Y_any_t1 | Lasso | -0.0049 (0.0251) | -0.19 | 0.8470 | 4301 | R2_l=0.117, R2_m=0.3396 |
| ReducedForm_DML_DID_CityFE | Sandbox_Pilot_Post | Y_sanction_t1 | LightGBM | -0.0208 (0.0233) | -0.89 | 0.3729 | 4301 | R2_l=0.0608, R2_m=0.3588 |
| ReducedForm_DML_DID_CityFE | Sandbox_Pilot_Post | Y_inquiry_t1 | LightGBM | -0.0066 (0.0157) | -0.42 | 0.6759 | 4301 | R2_l=0.1599, R2_m=0.3588 |
| ReducedForm_DML_DID_CityFE | Sandbox_Pilot_Post | Y_count_log_t1 | LightGBM | -0.0098 (0.0266) | -0.37 | 0.7127 | 4301 | R2_l=0.1667, R2_m=0.3588 |
| ReducedForm_TWFE_CityCluster | Sandbox_Pilot_Post | Y_any_t1 | TWFE_CityCluster | +0.0087 (0.0353) | +0.25 | 0.8047 | 4301 | R2_l=NA, R2_m=NA |
| ReducedForm_StackedDID_CityCluster | Sandbox_Pilot_Post | Y_any_t1 | StackedDID_CityCluster | +0.0045 (0.0388) | +0.11 | 0.9086 | 4960 | R2_l=NA, R2_m=NA |
| Policy_PLIV_CityFE | Sandbox_Pilot_Post | Y_any_t1 | LightGBM | -0.0594 (0.0909) | -0.65 | 0.5130 | 4301 | FS_F=7.7 |
| FirstStage_Policy_to_D_CityFE | Any_Pilot_Post | D_log_total | LightGBM | +0.3006*** (0.1092) | +2.75 | 0.0059 | 4301 | R2_l=0.2878, R2_m=0.3158 |
| FirstStage_Policy_to_D_CityFE | Any_Pilot_Post | D_mda_log | LightGBM | +0.2383** (0.1019) | +2.34 | 0.0194 | 4286 | R2_l=0.2654, R2_m=0.3177 |
| ReducedForm_DML_DID_CityFE | Any_Pilot_Post | Y_any_t1 | LightGBM | -0.0218 (0.0211) | -1.03 | 0.3009 | 4301 | R2_l=0.1291, R2_m=0.3231 |
| ReducedForm_DML_DID_CityFE | Any_Pilot_Post | Y_any_t1 | RandomForest | -0.0219 (0.0184) | -1.19 | 0.2351 | 4301 | R2_l=0.1014, R2_m=0.2747 |
| ReducedForm_DML_DID_CityFE | Any_Pilot_Post | Y_any_t1 | Lasso | -0.0028 (0.0202) | -0.14 | 0.8917 | 4301 | R2_l=0.117, R2_m=0.2969 |
| ReducedForm_DML_DID_CityFE | Any_Pilot_Post | Y_sanction_t1 | LightGBM | -0.0166 (0.0181) | -0.92 | 0.3580 | 4301 | R2_l=0.0608, R2_m=0.3231 |
| ReducedForm_DML_DID_CityFE | Any_Pilot_Post | Y_inquiry_t1 | LightGBM | -0.0033 (0.0152) | -0.22 | 0.8292 | 4301 | R2_l=0.1599, R2_m=0.3231 |
| ReducedForm_DML_DID_CityFE | Any_Pilot_Post | Y_count_log_t1 | LightGBM | -0.0026 (0.0190) | -0.14 | 0.8918 | 4301 | R2_l=0.1667, R2_m=0.3231 |
| ReducedForm_TWFE_CityCluster | Any_Pilot_Post | Y_any_t1 | TWFE_CityCluster | +0.0221 (0.0314) | +0.70 | 0.4814 | 4301 | R2_l=NA, R2_m=NA |
| ReducedForm_StackedDID_CityCluster | Any_Pilot_Post | Y_any_t1 | StackedDID_CityCluster | +0.0134 (0.0397) | +0.34 | 0.7359 | 4885 | R2_l=NA, R2_m=NA |
| Policy_PLIV_CityFE | Any_Pilot_Post | Y_any_t1 | LightGBM | -0.0324 (0.0642) | -0.51 | 0.6134 | 4301 | FS_F=9.3 |
