### Priority 2 & 5: Long-Range (N=96) & OOD Shift Generalization — Width d=64 (8 Seeds, Completed on Huawei CPU)
| Width (d) | Model | Params | ID Forecast MSE (95% CI) | OOD Shift MSE (95% CI) | Holm p (ID vs Abl-Seq) | Holm p (OOD vs Abl-Seq) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 64 | Base-StdTrans | 161,456 | 0.0998 [0.0958,0.1038] | 0.1606 [0.1566,0.1647] | 0.1260 | 0.0341 |
| 64 | Base-SwiGLU | 167,024 | 0.0978 [0.0935,0.1021] | 0.1652 [0.1586,0.1719] | 0.7192 | 0.5527 |
| 64 | v5-Full | 174,448 | 0.0984 [0.0938,0.1030] | 0.1646 [0.1589,0.1703] | 0.0669 | 0.6714 |
| 64 | Abl-Seq | 174,448 | 0.0980 [0.0934,0.1027] | 0.1642 [0.1583,0.1701] | ref | ref |
