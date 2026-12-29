| Category | Specification | Coef (SE) | t/z | p-val | N | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PLIV/IV (IV_Peer_ExProv_SubIndYr, NoSVD) | LightGBM | Y_any_t1 | +0.0633*** (0.0226) | +2.80 | 0.0051 | 4254 | First-stage F=110.65 |
| PLIV/IV (IV_Peer_ExProv_SubIndYr, NoSVD) | RandomForest | Y_any_t1 | +0.0372** (0.0157) | +2.36 | 0.0181 | 4254 | First-stage F=210.84 |
| PLIV/IV (IV_Peer_ExProv_SubIndYr, NoSVD) | Lasso | Y_any_t1 | +0.0467* (0.0271) | +1.72 | 0.0846 | 4254 | First-stage F=61.54 |
| PLIV/IV (IV_Peer_ExProv_SubIndYr, NoSVD) | Traditional_2SLS | Y_any_t1 | +0.0398 (0.0276) | +1.44 | 0.1493 | 4254 | First-stage F=62.85 |
| PLIV/IV (IV_Peer_ExProv_SubIndYr, NoSVD) | LightGBM | Y_count_log_t1 | +0.0424* (0.0221) | +1.92 | 0.0552 | 4254 | First-stage F=110.65 |
| PLIV/IV (IV_Peer_ExProv_SubIndYr, NoSVD) | RandomForest | Y_count_log_t1 | +0.0276* (0.0158) | +1.75 | 0.0809 | 4254 | First-stage F=210.84 |
| PLIV/IV (IV_Peer_ExProv_SubIndYr, NoSVD) | Lasso | Y_count_log_t1 | +0.0274 (0.0255) | +1.08 | 0.2819 | 4254 | First-stage F=61.54 |
| PLIV/IV (IV_Peer_ExProv_SubIndYr, NoSVD) | Traditional_2SLS | Y_count_log_t1 | +0.0150 (0.0281) | +0.53 | 0.5939 | 4254 | First-stage F=62.85 |
| PLIV/IV (IV_Peer_ExProv_SubIndYr, SVD) | LightGBM | Y_any_t1 | +0.3170** (0.1325) | +2.39 | 0.0167 | 4254 | First-stage F=9.67 |
| PLIV/IV (IV_Peer_ExProv_SubIndYr, SVD) | RandomForest | Y_any_t1 | +0.0743*** (0.0273) | +2.72 | 0.0065 | 4254 | First-stage F=84.32 |
| PLIV/IV (IV_Peer_ExProv_SubIndYr, SVD) | Lasso | Y_any_t1 | +0.5684 (0.4278) | +1.33 | 0.1840 | 4254 | First-stage F=2.44 |
| PLIV/IV (IV_Peer_SubIndYr, NoSVD) | LightGBM | Y_any_t1 | +0.0576*** (0.0221) | +2.61 | 0.0090 | 4254 | First-stage F=114.37 |
| PLIV/IV (IV_Peer_SubIndYr, NoSVD) | RandomForest | Y_any_t1 | +0.0327** (0.0156) | +2.10 | 0.0357 | 4254 | First-stage F=218.6 |
| PLIV/IV (IV_Peer_SubIndYr, NoSVD) | Lasso | Y_any_t1 | +0.0361 (0.0260) | +1.39 | 0.1643 | 4254 | First-stage F=59.44 |
| PLIV/IV (IV_Peer_SubIndYr, NoSVD) | Traditional_2SLS | Y_any_t1 | +0.0275 (0.0280) | +0.98 | 0.3265 | 4254 | First-stage F=61.57 |
| PLIV/IV (IV_DistHZ_Trend, NoSVD) | LightGBM | Y_any_t1 | +0.2061*** (0.0639) | +3.22 | 0.0013 | 4301 | First-stage F=23.89 |
| PLIV/IV (IV_DistHZ_Trend, NoSVD) | Lasso | Y_any_t1 | +0.3433 (0.2904) | +1.18 | 0.2372 | 4301 | First-stage F=1.51 |
| PLIV/IV (IV_DistHZ_Trend, NoSVD) | Traditional_2SLS | Y_any_t1 | +0.6418 (1.5144) | +0.42 | 0.6717 | 4301 | First-stage F=0.2 |
| Alternative_Treatment | Alt_D: MD&A Only Excl. Risk (LightGBM) | +0.0230*** (0.0088) | +2.62 | 0.0089 | 4286 | R2_l=0.138, R2_m=0.646 |
| Alternative_Treatment | Alt_D: MD&A Only Excl. Risk (RandomForest) | +0.0147* (0.0079) | +1.86 | 0.0632 | 4286 | R2_l=0.111, R2_m=0.457 |
| Alternative_Treatment | Alt_D: MD&A Only Excl. Risk (Lasso) | +0.0276*** (0.0092) | +2.99 | 0.0028 | 4286 | R2_l=0.124, R2_m=0.658 |
| Alternative_Treatment | Alt_D: Standardized Per 10k Chars (D_per10k) | +0.0141** (0.0071) | +1.98 | 0.0477 | 4301 | R2_l=0.136, R2_m=0.547 |
| Alternative_Treatment | SubDim 1: AI Technology (D_AI) | -0.0071 (0.0117) | -0.61 | 0.5433 | 4301 | R2_l=0.136, R2_m=0.604 |
| Alternative_Treatment | SubDim 2: Big Data Technology (D_BD) | +0.0189* (0.0112) | +1.68 | 0.0930 | 4301 | R2_l=0.136, R2_m=0.555 |
| Alternative_Treatment | SubDim 3: Cloud Computing (D_CC) | +0.0278*** (0.0100) | +2.77 | 0.0056 | 4301 | R2_l=0.136, R2_m=0.487 |
| Alternative_Treatment | SubDim 4: Blockchain (D_BC) | -0.0147 (0.0166) | -0.88 | 0.3765 | 4301 | R2_l=0.136, R2_m=0.320 |
| Alternative_Treatment | SubDim 5: Digital/FinTech Applications (D_ADT) | +0.0255*** (0.0083) | +3.09 | 0.0020 | 4301 | R2_l=0.136, R2_m=0.396 |
| Violation_Type | Outcome: Information Disclosure Violations (Y_disclosure) [Full] | +0.0262*** (0.0080) | +3.29 | 0.0010 | 4301 | R2_l=0.145, R2_m=0.613 |
| Violation_Type | Outcome: Information Disclosure Violations (Y_disclosure) [MD&A] | +0.0207** (0.0084) | +2.47 | 0.0134 | 4286 | R2_l=0.142, R2_m=0.646 |
| Violation_Type | Outcome: Operational / Fund Violations (Y_operation) [Full] | +0.0136*** (0.0047) | +2.92 | 0.0035 | 4301 | R2_l=0.005, R2_m=0.613 |
| Violation_Type | Outcome: Operational / Fund Violations (Y_operation) [MD&A] | +0.0109** (0.0056) | +1.96 | 0.0496 | 4286 | R2_l=0.002, R2_m=0.646 |
| Violation_Type | Outcome: Formal Regulatory Sanctions (Y_sanction) [Full] | +0.0270*** (0.0068) | +4.00 | 0.0001 | 4301 | R2_l=0.065, R2_m=0.613 |
| Violation_Type | Outcome: Formal Regulatory Sanctions (Y_sanction) [MD&A] | +0.0247*** (0.0069) | +3.59 | 0.0003 | 4286 | R2_l=0.069, R2_m=0.646 |
| Violation_Type | Outcome: Exchange Inquiry Letters (Y_inquiry) [Full] | +0.0109 (0.0069) | +1.56 | 0.1179 | 4301 | R2_l=0.160, R2_m=0.613 |
| Violation_Type | Outcome: Exchange Inquiry Letters (Y_inquiry) [MD&A] | +0.0113 (0.0074) | +1.51 | 0.1299 | 4286 | R2_l=0.162, R2_m=0.646 |
| Sample_and_Spec | Sample: Exclude 2025 Right-Censored (2012-2024) | +0.0347*** (0.0085) | +4.06 | 0.0000 | 3858 | R2_l=0.136, R2_m=0.613 |
| Sample_and_Spec | Sample: Exclude 2024-2025 Recent (2012-2023) | +0.0328*** (0.0094) | +3.49 | 0.0005 | 3423 | R2_l=0.136, R2_m=0.612 |
| Sample_and_Spec | Sample: Exclude ST / *ST Firms | +0.0305*** (0.0080) | +3.80 | 0.0001 | 4176 | R2_l=0.134, R2_m=0.603 |
| Sample_and_Spec | Sample: Exclude COVID-19 Years (2020-2021) | +0.0303*** (0.0081) | +3.74 | 0.0002 | 3563 | R2_l=0.121, R2_m=0.615 |
| Sample_and_Spec | Sample: Exclude 4 Municipalities (BJ/SH/TJ/CQ) | +0.0295*** (0.0093) | +3.17 | 0.0015 | 3482 | R2_l=0.131, R2_m=0.605 |
| Sample_and_Spec | Sample: Post-2014 Standardized Window (2014-2025) | +0.0284*** (0.0086) | +3.31 | 0.0009 | 3961 | R2_l=0.128, R2_m=0.600 |
| Sample_and_Spec | Spec: DoubleML K=3 Cross-Fitting | +0.0272*** (0.0083) | +3.27 | 0.0011 | 4301 | R2_l=0.134, R2_m=0.612 |
| Sample_and_Spec | Spec: DoubleML K=10 Cross-Fitting | +0.0289*** (0.0080) | +3.61 | 0.0003 | 4301 | R2_l=0.136, R2_m=0.616 |
| Sample_and_Spec | Spec: Unwinsorized Controls (0%/100%) | +0.0310*** (0.0081) | +3.80 | 0.0001 | 4301 | R2_l=0.139, R2_m=0.612 |
| Sample_and_Spec | Spec: 2%/98% Winsorized Controls | +0.0300*** (0.0081) | +3.69 | 0.0002 | 4301 | R2_l=0.140, R2_m=0.614 |
| Sample_and_Spec | Spec: 5%/95% Winsorized Controls | +0.0275*** (0.0082) | +3.33 | 0.0009 | 4301 | R2_l=0.139, R2_m=0.612 |
| Sample_and_Spec | Spec: Excl. Potential Mediator Controls (Big4/Mfee/ATO) | +0.0295*** (0.0079) | +3.76 | 0.0002 | 4301 | R2_l=0.135, R2_m=0.611 |
| Sample_and_Spec | Spec: Strict In-Fold TF-IDF+SVD (Zero-Leakage) | +0.0207*** (0.0077) | +2.69 | 0.0071 | 4301 | R2_l=0.130, R2_m=0.572 |
| Placebo | Placebo: Future Lead D_{i,t+2} -> Past Y_{i,t+1} | +0.0096 (0.0087) | +1.10 | 0.2695 | 3348 | R2_l=0.130, R2_m=0.526 |
