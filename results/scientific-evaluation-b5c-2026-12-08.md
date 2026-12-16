# B5-C · Scientific evaluation

The frozen B5 validation scored **521 examples, 57,373 positions and 140 source groups** for M0 and all 12 trained checkpoints. Pass three is primary. The evaluator computed FP32 SDPA teacher probabilities once per example and reused them across variants. The published score rows contain per-position scalar metrics. The paired 95% bootstrap intervals use 2,000 source-group draws at seed 42, stratified by workload.

## Pass-three alignment

Each cell shows token-weighted / source-group-balanced means. Forward KL is in nats. TV and the three accuracy or probability metrics are proportions.

| Checkpoint | Forward KL | TV | Top-1 agreement | Teacher argmax probability | Reference accuracy |
| --- | --- | --- | --- | --- | --- |
| M0 | 0.58624 / 0.58151 | 0.31310 / 0.25756 | 0.67363 / 0.74066 | 0.44767 / 0.60669 | 0.49420 / 0.65290 |
| M2@3 | 0.56223 / 0.42913 | 0.30502 / 0.22299 | 0.68049 / 0.77974 | 0.45630 / 0.63661 | 0.49419 / 0.68295 |
| M3@3 | 0.56137 / 0.42745 | 0.30556 / 0.22518 | 0.68042 / 0.77985 | 0.45509 / 0.63383 | 0.49408 / 0.68322 |
| M3-Random@3 | 0.56154 / 0.42759 | 0.30522 / 0.22347 | 0.68044 / 0.78021 | 0.45565 / 0.63571 | 0.49427 / 0.68338 |
| M-Entropy@3 | 0.56187 / 0.42890 | 0.30547 / 0.22364 | 0.68041 / 0.77992 | 0.45513 / 0.63545 | 0.49410 / 0.68316 |

Positive paired effects mean improved alignment. Brackets contain paired 95% intervals. Relative effects divide the absolute effect by the same control under each weighting scheme.

| Contrast | Cohort | Positions / groups | Token-weighted KL | Group-balanced KL | Relative % token / group |
| --- | --- | --- | --- | --- | --- |
| M2@3 vs M0 | All validation | 57,373 / 140 | 0.02401 [0.01941, 0.02949] | 0.15238 [0.12690, 0.18180] | 4.10 / 26.20 |
| M2@3 vs M0 | Natural text | 55,629 / 100 | 0.01027 [0.00717, 0.01381] | 0.02709 [0.02043, 0.03442] | 1.75 / 4.76 |
| M2@3 vs M0 | Synthetic retrieval | 1,744 / 40 | 0.46253 [0.37324, 0.56636] | 0.46559 [0.37705, 0.57141] | 76.01 / 75.92 |
| M2@3 vs M0 | PG-19 | 41,728 / 40 | 0.00079 [-0.00198, 0.00345] | 0.00059 [-0.00209, 0.00313] | 0.13 / 0.10 |
| M2@3 vs M0 | PG-19 4K | 14,208 / 25 | 0.00153 [-0.00266, 0.00533] | 0.00173 [-0.00236, 0.00588] | 0.24 / 0.29 |
| M2@3 vs M0 | PG-19 8K | 13,568 / 25 | -0.00227 [-0.00522, 0.00157] | -0.00116 [-0.00475, 0.00264] | -0.40 / -0.20 |
| M2@3 vs M0 | UltraChat | 13,901 / 60 | 0.03871 [0.02883, 0.05033] | 0.04476 [0.03370, 0.05755] | 7.18 / 8.12 |
| M3@3 vs M2@3 | All validation | 57,373 / 140 | 0.00086 [0.00051, 0.00125] | 0.00169 [-0.00045, 0.00416] | 0.15 / 0.39 |
| M3@3 vs M2@3 | Natural text | 55,629 / 100 | 0.00076 [0.00047, 0.00106] | 0.00088 [0.00041, 0.00131] | 0.13 / 0.16 |
| M3@3 vs M2@3 | Synthetic retrieval | 1,744 / 40 | 0.00397 [-0.00377, 0.01264] | 0.00369 [-0.00373, 0.01181] | 2.72 / 2.50 |
| M3@3 vs M2@3 | PG-19 | 41,728 / 40 | 0.00068 [0.00035, 0.00105] | 0.00072 [0.00035, 0.00113] | 0.11 / 0.12 |
| M3@3 vs M2@3 | PG-19 4K | 14,208 / 25 | 0.00072 [0.00018, 0.00122] | 0.00070 [0.00009, 0.00130] | 0.11 / 0.12 |
| M3@3 vs M2@3 | PG-19 8K | 13,568 / 25 | 0.00071 [0.00030, 0.00120] | 0.00063 [-0.00009, 0.00127] | 0.12 / 0.11 |
| M3@3 vs M2@3 | UltraChat | 13,901 / 60 | 0.00102 [0.00053, 0.00155] | 0.00099 [0.00023, 0.00172] | 0.20 / 0.20 |
| M3@3 vs M3-Random@3 | All validation | 57,373 / 140 | 0.00017 [-0.00019, 0.00053] | 0.00015 [-0.00251, 0.00287] | 0.03 / 0.03 |
| M3@3 vs M3-Random@3 | Natural text | 55,629 / 100 | 0.00013 [-0.00012, 0.00038] | -0.00008 [-0.00055, 0.00039] | 0.02 / -0.02 |
| M3@3 vs M3-Random@3 | Synthetic retrieval | 1,744 / 40 | 0.00149 [-0.00729, 0.01034] | 0.00073 [-0.00873, 0.00974] | 1.04 / 0.50 |
| M3@3 vs M3-Random@3 | PG-19 | 41,728 / 40 | 0.00018 [-0.00009, 0.00047] | 0.00017 [-0.00014, 0.00051] | 0.03 / 0.03 |
| M3@3 vs M3-Random@3 | PG-19 4K | 14,208 / 25 | 0.00018 [-0.00029, 0.00067] | 0.00030 [-0.00019, 0.00081] | 0.03 / 0.05 |
| M3@3 vs M3-Random@3 | PG-19 8K | 13,568 / 25 | 0.00035 [-0.00008, 0.00084] | 0.00038 [-0.00044, 0.00120] | 0.06 / 0.06 |
| M3@3 vs M3-Random@3 | UltraChat | 13,901 / 60 | -0.00002 [-0.00053, 0.00051] | -0.00025 [-0.00099, 0.00050] | -0.00 / -0.05 |
| M3@3 vs M-Entropy@3 | All validation | 57,373 / 140 | 0.00050 [0.00016, 0.00087] | 0.00146 [-0.00071, 0.00391] | 0.09 / 0.34 |
| M3@3 vs M-Entropy@3 | Natural text | 55,629 / 100 | 0.00039 [0.00011, 0.00064] | 0.00051 [0.00002, 0.00099] | 0.07 / 0.09 |
| M3@3 vs M-Entropy@3 | Synthetic retrieval | 1,744 / 40 | 0.00411 [-0.00359, 0.01274] | 0.00383 [-0.00376, 0.01218] | 2.81 / 2.59 |
| M3@3 vs M-Entropy@3 | PG-19 | 41,728 / 40 | 0.00030 [-0.00001, 0.00059] | 0.00034 [0.00000, 0.00065] | 0.05 / 0.06 |
| M3@3 vs M-Entropy@3 | PG-19 4K | 14,208 / 25 | 0.00031 [-0.00013, 0.00075] | 0.00029 [-0.00029, 0.00081] | 0.05 / 0.05 |
| M3@3 vs M-Entropy@3 | PG-19 8K | 13,568 / 25 | 0.00045 [0.00001, 0.00096] | 0.00034 [-0.00056, 0.00110] | 0.08 / 0.06 |
| M3@3 vs M-Entropy@3 | UltraChat | 13,901 / 60 | 0.00065 [0.00011, 0.00118] | 0.00062 [-0.00018, 0.00140] | 0.13 / 0.12 |

Uniform KD improved overall KL by 4.10% token-weighted and 26.20% group-balanced at pass three. Retrieval contributed the largest improvement. Both natural-text estimates favored M2 over M0, while both PG-19-only intervals crossed zero. On UltraChat, M2 increased teacher top-1 agreement by 1.17977 [0.69667, 1.70568] percentage points and changed reference accuracy by -1.59701 [-2.01623, -1.19470] points. M3's small KL gain over M2 on UltraChat came with a -0.07888 [-0.10507, -0.04974]-point change in draft probability assigned to the teacher argmax.

The CSV includes paired effects and intervals for all five metrics, workloads, context categories, evidence distances and sensitivity quintiles. [Absolute metrics](summaries/b5bc/absolute-metrics.csv) · [Paired contrasts](summaries/b5bc/paired-contrasts.csv) · [Member A alignment](summaries/b5bc/member-a-alignment.csv)

## Where the gains occur

The interaction below estimates the incremental KL gain of M3 over M2 in Q5 minus Q1. Quintiles use the B5 training boundaries within each workload. On the pooled cohort, each workload keeps its own boundaries. The quintile plots include M3 versus M3-Random and M-Entropy. [Quintile figure](../docs/figures/b5bc/dependency-quintiles.svg) · [Numerical data](../docs/figures/b5bc/dependency-quintiles.csv)

| Workload | Q1 / Q5 positions | Groups in both | Token-weighted | Group-balanced |
| --- | --- | --- | --- | --- |
| all | 13,602 / 12,473 | 96 | 0.00352 [0.00235, 0.00490] | 0.02296 [0.01370, 0.03494] |
| pg19 | 9,433 / 8,718 | 40 | 0.00231 [0.00132, 0.00317] | 0.00246 [0.00140, 0.00350] |
| retrieval | 463 / 288 | 40 | 0.08079 [0.04467, 0.12132] | 0.06550 [0.03793, 0.09812] |
| ultrachat | 3,706 / 3,467 | 16 | 0.00006 [-0.00135, 0.00151] | 0.00082 [-0.00106, 0.00271] |

Against matched random weights, M3 improved pooled Q5 KL by 0.00235 [0.00109, 0.00364] nats and PG-19 Q5 KL by 0.00190 [0.00097, 0.00282] nats. Retrieval Q5 improved by 0.04934 [0.00594, 0.09135] nats. The overall M3 versus M3-Random interval crossed zero under both weighting schemes. The positive Q5 contrasts locate the signal among high-sensitivity positions in this seed.

M3 versus M2 yielded 0.00397 [-0.00377, 0.01264] nats in retrieval and 0.00076 [0.00047, 0.00106] nats in natural text. The larger gain in retrieval is compatible with a retrieval-skewed benefit. The workloads also differ in baseline KL and sensitivity. The global sensitivity transform assigned 66.15% of added weighting mass to synthetic retrieval. The workload-normalized diagnostic would assign 14.56% to retrieval and 55.43% to PG-19. Testing whether the allocation caused this pattern requires controlled training.

## Trajectories and early stopping

| Method | Cohort | Pass 1 KL | Pass 2 KL | Pass 3 KL | Pass 3 vs 2 paired KL improvement |
| --- | --- | --- | --- | --- | --- |
| M2 | All validation | 0.55055 | 0.55491 | 0.56223 | -0.00732 [-0.00828, -0.00635] |
| M2 | Natural text | 0.56316 | 0.56737 | 0.57528 | -0.00790 [-0.00878, -0.00704] |
| M2 | UltraChat | 0.48819 | 0.49287 | 0.50050 | -0.00764 [-0.00937, -0.00605] |
| M3 | All validation | 0.55083 | 0.55486 | 0.56137 | -0.00651 [-0.00738, -0.00562] |
| M3 | Natural text | 0.56348 | 0.56701 | 0.57451 | -0.00750 [-0.00834, -0.00671] |
| M3 | UltraChat | 0.48845 | 0.49244 | 0.49948 | -0.00704 [-0.00851, -0.00570] |
| M3-Random | All validation | 0.55051 | 0.55449 | 0.56154 | -0.00705 [-0.00801, -0.00610] |
| M3-Random | Natural text | 0.56329 | 0.56698 | 0.57464 | -0.00766 [-0.00856, -0.00681] |
| M3-Random | UltraChat | 0.48838 | 0.49230 | 0.49946 | -0.00716 [-0.00865, -0.00574] |
| M-Entropy | All validation | 0.55048 | 0.55478 | 0.56187 | -0.00709 [-0.00800, -0.00611] |
| M-Entropy | Natural text | 0.56308 | 0.56718 | 0.57490 | -0.00772 [-0.00856, -0.00687] |
| M-Entropy | UltraChat | 0.48810 | 0.49273 | 0.50013 | -0.00740 [-0.00915, -0.00582] |

Unweighted training KL improved while held-out KL worsened from pass two to pass three for M2, M3, M3-Random, M-Entropy. The paired token-weighted intervals exclude zero. The lowest overall token-weighted held-out KL was at M2 pass 1, M3 pass 1, M3-Random pass 1, M-Entropy pass 1. These point-estimate minima identify early-stopping candidates while pass three remains the primary comparison. [Trajectories](../docs/figures/b5bc/heldout-trajectories.svg) · [Paired trajectory data](summaries/b5bc/trajectories.csv)

## B4 versus B5 on the same validation examples

All B5 checkpoints were rescored on the unchanged 34-example B4 validation cohort. M0 reproduced all five archived metrics exactly. The table compares the pass-three paired effect from each training stage on those same source groups. The training set grew from 7,443 to 49,987 unique supervised positions. PG-19 rose from 43.0% to 49.9% of supervised positions, UltraChat fell from 50.2% to 40.0%, and retrieval rose from 6.9% to 10.1%. Retrieval's share of M3's added mass rose from 30.44% to 66.15%. These changes confound the effect of size alone.

| Change from B4 to B5 | Cohort | Positions / groups | Token-weighted KL | Group-balanced KL |
| --- | --- | --- | --- | --- |
| M2 vs M0 | All validation | 5,162 / 20 | 0.00090 [-0.00435, 0.00617] | 0.00976 [-0.00645, 0.02590] |
| M2 vs M0 | Natural text | 5,082 / 18 | -0.00096 [-0.00540, 0.00343] | 0.00036 [-0.00582, 0.00671] |
| M2 vs M0 | UltraChat | 2,138 / 9 | 0.00065 [-0.00694, 0.00925] | 0.00510 [-0.00535, 0.01598] |
| M2 vs M0 | PG-19 4K | 1,152 / 3 | -0.00460 [-0.00786, 0.00309] | -0.00268 [-0.00786, 0.00309] |
| M2 vs M0 | PG-19 8K | 896 / 3 | 0.00103 [-0.02782, 0.00880] | -0.00637 [-0.02782, 0.00880] |
| M3 vs M2 | All validation | 5,162 / 20 | 0.00012 [-0.00130, 0.00140] | -0.00062 [-0.00591, 0.00465] |
| M3 vs M2 | Natural text | 5,082 / 18 | 0.00036 [-0.00054, 0.00114] | -0.00008 [-0.00128, 0.00094] |
| M3 vs M2 | UltraChat | 2,138 / 9 | 0.00033 [-0.00157, 0.00191] | -0.00039 [-0.00250, 0.00158] |
| M3 vs M2 | PG-19 4K | 1,152 / 3 | 0.00037 [-0.00126, 0.00185] | 0.00051 [-0.00126, 0.00185] |
| M3 vs M2 | PG-19 8K | 896 / 3 | 0.00036 [-0.00302, 0.00129] | -0.00033 [-0.00302, 0.00129] |
| M3 vs M3-Random | All validation | 5,162 / 20 | -0.00059 [-0.00293, 0.00137] | -0.00332 [-0.01155, 0.00489] |
| M3 vs M3-Random | Natural text | 5,082 / 18 | 0.00009 [-0.00125, 0.00121] | -0.00045 [-0.00182, 0.00087] |
| M3 vs M3-Random | UltraChat | 2,138 / 9 | 0.00007 [-0.00251, 0.00252] | -0.00025 [-0.00271, 0.00219] |
| M3 vs M3-Random | PG-19 4K | 1,152 / 3 | 0.00125 [-0.00044, 0.00197] | 0.00083 [-0.00044, 0.00197] |
| M3 vs M3-Random | PG-19 8K | 896 / 3 | 0.00006 [-0.00415, 0.00171] | -0.00119 [-0.00415, 0.00171] |
| M3 vs M-Entropy | All validation | 5,162 / 20 | -0.00065 [-0.00234, 0.00088] | -0.00204 [-0.00797, 0.00383] |
| M3 vs M-Entropy | Natural text | 5,082 / 18 | -0.00026 [-0.00140, 0.00068] | -0.00057 [-0.00195, 0.00064] |
| M3 vs M-Entropy | UltraChat | 2,138 / 9 | 0.00000 [-0.00192, 0.00142] | -0.00063 [-0.00317, 0.00154] |
| M3 vs M-Entropy | PG-19 4K | 1,152 / 3 | -0.00074 [-0.00368, 0.00194] | -0.00047 [-0.00368, 0.00194] |
| M3 vs M-Entropy | PG-19 8K | 896 / 3 | -0.00027 [-0.00350, 0.00031] | -0.00100 [-0.00350, 0.00031] |

On the shared cohort, B5 M2 reduced KL relative to B4 M2 by 0.01047 [0.00540, 0.01591] nats at pass one and 0.00090 [-0.00435, 0.00617] at pass three. All four overall pass-three changes in the table have intervals spanning zero, including the M3-versus-random comparison. B4 M2's held-out KL was 0.55179, 0.55135 and 0.55967 at passes one, three and five. B5 M2 rose from 0.54132 to 0.54460 to 0.55045 over its three passes on the same examples. The scaled run reached its minimum earlier, and most of the pass-one advantage had narrowed by pass three.

The historical data include each method's pass-one and pass-three change, the four paired contrasts at matched passes and absolute learning curves. [Historical comparison](summaries/b5bc/b4-comparison.csv) · [Historical learning curves and intervals](summaries/b5bc/b4-alignment-trajectories.csv) · [B4-C report](scientific-evaluation-b4c-2026-12-04.md)

## Cost and scope

Held-out evaluation consumed **0.565 summed GPU-hours** for B5 and **0.034 GPU-hours** for historical scoring including model loading. B5 workers peaked at 14.80 GiB allocated and 18.54 GiB reserved. Teacher top-1 changed from the frozen scores at 0 B5 positions. Reported intervals describe held-out source-group variability for this seed. Teacher-forced scores measure conditional alignment. Acceptance, throughput, latency and speedup belong to Member A's systems evaluation.

## B5-D recommendation

Test the frozen workload-normalized M3 and a matching within-workload/context randomized control. The natural-text contrast with M3-Random was 0.00013 [-0.00012, 0.00038] nats. The matched experiment can test whether the signal produces a broader benefit after reallocating added weight. Carry pass one as an early-stopping candidate.

The decision criteria used here are positive natural-text KL intervals for M3 versus M2 and M3-Random under both weighting schemes, alongside a nonnegative token-weighted UltraChat KL gain versus M2. This is a follow-up decision rule applied after training. The primary scientific comparisons remain the frozen B5-A3 contrasts at pass three.
