# OL1 pressure budget and gradient interaction

All 712 recorded boundaries, including the first zero-learning-rate boundary. Raw r=λ||w_safe||/(||u||+ε); cap b=1; effective λ=λ×trust_scale. The IQR spans empirical optimizer boundaries, not confidence across seeds. Projection counts negative Adam-direction conflicts; gradient conflicts use the separate task/pressure gradient dot. Full distributions and eligible parameter counts are in data/tables.json. For historical Ph λ=1, cap activity/effective λ/budget are derived from logged trust_scale, λ and the recorded b; newer runs logged them directly. Ph averages six h tensors with 65 eligible parameter tensors; P2 averages twelve h/z tensors with 69. Cross-recipe differences do not isolate z pressure.

| Recipe | λ | Median raw r | Raw r IQR | Max raw r | Median applied r | Capped boundaries | Capped % | Median effective λ | Projected | Gradient conflicts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T2/Ph | 1 | 0.3571 | 0.3193–0.3882 | 14.9259 | 0.3571 | 2/712 | 0.28 | 1.0000 | 710/712 | 483/712 |
| T2/Ph | 1.5 | 0.4643 | 0.3808–0.5430 | 29.1070 | 0.4643 | 2/712 | 0.28 | 1.5000 | 711/712 | 493/712 |
| T2/Ph | 2 | 0.7441 | 0.5102–0.8777 | 38.8094 | 0.7441 | 14/712 | 1.97 | 2.0000 | 711/712 | 522/712 |
| T2/Ph | 5 | 0.9408 | 0.6305–1.3531 | 97.0187 | 0.9408 | 313/712 | 43.96 | 5.0000 | 711/712 | 580/712 |
| T2/P2 | 1 | 0.7521 | 0.6387–0.8630 | 24.3544 | 0.7521 | 11/712 | 1.54 | 1.0000 | 712/712 | 449/712 |
| T2/P2 | 1.5 | 0.7487 | 0.5785–0.8203 | 36.5312 | 0.7487 | 60/712 | 8.43 | 1.5000 | 712/712 | 495/712 |
| T2/P2 | 2 | 0.6324 | 0.5093–0.7201 | 48.7094 | 0.6324 | 5/712 | 0.70 | 2.0000 | 712/712 | 498/712 |
| T2/P2 | 5 | 0.7622 | 0.6305–0.8889 | 121.7451 | 0.7622 | 11/712 | 1.54 | 5.0000 | 712/712 | 591/712 |
