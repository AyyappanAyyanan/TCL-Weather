### Priority 2 & 5: Long-Range (N=96) & OOD Shift Generalization — Width d=128 (8 Seeds, NVIDIA RTX A400)
| Width (d) | Model | Params | ID Forecast MSE (95% CI) | OOD Shift MSE (95% CI) | Holm p (ID vs Abl-Seq) | Holm p (OOD vs Abl-Seq) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 128 | Base-StdTrans | 617,776 | 0.1038 [0.0982,0.1093] | 0.1707 [0.1613,0.1800] | 1.0000 | 0.0777 |
| 128 | Base-SwiGLU | 641,968 | 0.1042 [0.0970,0.1114] | 0.1752 [0.1643,0.1861] | 0.9625 | 0.5108 |
| 128 | v5-Full | 656,816 | 0.1063 [0.1013,0.1113] | 0.1801 [0.1743,0.1858] | 0.3154 | 0.2728 |
| 128 | Abl-Seq | 656,816 | 0.1043 [0.1000,0.1086] | 0.1774 [0.1725,0.1824] | ref | ref |
