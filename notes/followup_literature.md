# Follow-up paper: literature scan (2026-12-24)

Web search with generic keywords only. Evidence level per entry: **[F]** abstract page fetched (summary model, not the full PDF), **[S]** search-result snippet only, **[M]** venue/year from memory, check before citing. No full PDF was read; read the ones you cite. "Not found" below means "not found in about 45 searches", not "does not exist".

## 1. Error guarantees: conformal, risk control, FDR

| Paper (year, venue) | Link | One-line finding |
|---|---|---|
| Angelopoulos, Bates, Fisch, Lei, Schuster, Conformal Risk Control (ICLR 2024) [F, venue S] | https://arxiv.org/abs/2208.02814 | Calibrates one threshold so the expected value of a monotone loss stays below alpha, under exchangeability. |
| Angelopoulos, Bates, Candes, Jordan, Lei, Learn then Test (arXiv 2021; AoAS [M]) [F] | https://arxiv.org/abs/2110.01052 | High-probability risk control by multiple testing over parameter values; does not need monotonicity (our tau/delta/n_min rule is multi-parameter). |
| Bates, Candes, Lei, Romano, Sesia, Testing for outliers with conformal p-values (Ann. Stat. 2023) [F] | https://arxiv.org/abs/2104.08279 | Conformal p-values from a null reference set allow FDR control with Benjamini-Hochberg (marginal sense). |
| Xie, Zhou, Liang, Favaro, Sesia, Conformal inference for open-set and imbalanced classification (arXiv 2025) [F] | https://arxiv.org/abs/2510.13037 | Marginal coverage when test labels may be new; face data is one experiment. Image-level, no video, no session decision. |
| Khazem, Identities, not pairs: distribution-free false-accept control for embedding verification (arXiv 10/2026) [F] | https://arxiv.org/abs/2610.35277 | Impostor pairs share identities, so pair-level calibration is unreliable; bounds marginal FAR under identity exchangeability. 1:1 verification; faces apparently not among the benchmarks [S, conflicting: check]. |
| Lee, Barber, Willett, Distribution-free inference with hierarchical data (ACM Journal of Data Science 2026, doi:10.1145/3786352; arXiv 2023) [S] | https://arxiv.org/abs/2306.06342 | Conformal inference when data come in groups with repeated measurements (our faces within tracks within students). |
| Farinhas, Zerva, Ulmer, Martins, Non-exchangeable conformal risk control (ICLR 2024) [S] | https://arxiv.org/abs/2310.01262 | Weighted CRC with a bounded loss of the guarantee when exchangeability fails (new day, new class). |
| Older work: Automatic face recognition with well-calibrated confidence measures (Machine Learning, 2018/2019 [M]) [S] | https://link.springer.com/article/10.1007/s10994-018-5756-7 | Conformal prediction on face recognition, closed-set only. |

## 2. Open-set / watchlist identification and classroom attendance

| Paper (year, venue) | Link | One-line finding |
|---|---|---|
| Gunther et al., Toward open-set face recognition (CVPRW 2017) [S] | https://openaccess.thecvf.com/content_cvpr_2017_workshops/w6/papers/Gunther_Toward_Open-Set_Face_CVPR_2017_paper.pdf | Unknown rejection is much harder than closed-set matching; standard baseline reference. |
| Kasım, Boult, Mora, Biesseck, Ribeiro, Schlueter, Repák, Vareto, Menotti, Schwartz, Günther, Watchlist Challenge: 3rd Open-set Face Detection and Identification (IJCB 2024) [S] | https://arxiv.org/abs/2409.07220 | Open-set performance on surveillance video still lags; results depend strongly on the threshold, which was set on test data. |
| Su, Kim, Liu, Jain, Liu, Open-set biometrics: beyond good closed-set models (ECCV 2024) [F] | https://arxiv.org/abs/2407.16133 | Training losses that lower the maximum impostor score improve open-set results; no error guarantee. |
| Pangelinan, Bhatta, King, Bowyer, Rank-1 identity consensus predicts gallery enrollment (arXiv 2026) [F] | https://arxiv.org/abs/2607.12903 | A fixed score threshold collapses on degraded probes; agreement of several matchers holds up. No guarantee. A strong baseline to compare against. |
| Bhatta et al., Are you in or out (of gallery)? (arXiv 2025, ICCVW 2025 [S]) [F] | https://arxiv.org/abs/2508.06357 | Ranks of the rank-1 identity's other images predict in/out of gallery. |
| Trivedi et al., Towards robust classroom attendance (CICON 2026) [F] | https://arxiv.org/abs/2609.22750 | Typical current attendance paper: closed-set Top-1 (99.75%) on face crops; no open-set or session error in the abstract. |
| Mao, Li, Yin, Who missed the class? — Unifying multi-face detection, tracking and recognition in videos (ICME 2014) [S] | https://ieeexplore.ieee.org/document/6890334 | Tracklet-based classroom attendance from video; older, no guarantee. |

Deployment context for the ethics section: the Swedish data authority fined a school trial of face-recognition attendance in 2019 (consent judged invalid, less intrusive means exist) [S] https://www.imy.se/en/about-us/arkiv/nyhetsarkiv/facial-recognition-in-school-renders-swedens-first-gdpr-fine/ ; a French court blocked school access pilots in 2020 [S] https://bird.tools/french-court-rules-against-facial-recognition-in-high-schools/ .

## 3. Longitudinal drift and template update

| Paper (year, venue) | Link | One-line finding |
|---|---|---|
| Best-Rowden, Jain, Longitudinal study of automatic face recognition (TPAMI 40(1):148-162, 2018, doi:10.1109/TPAMI.2017.2652466) [S] | https://ieeexplore.ieee.org/document/7815403/ | Genuine scores fall with elapsed time, measured over years. |
| Deb, Nain, Jain, Longitudinal study of child face recognition (ICB 2018) [F, venue S] | https://arxiv.org/abs/1711.03990 | Same question for ages 2 to 18; the scale is years. |
| Biggio, Fumera, Roli, Didaci, Poisoning adaptive biometric systems (S+SSPR 2012 [M]) [S] | https://link.springer.com/chapter/10.1007/978-3-642-34166-3_46 | Self-updating templates can be gradually taken over by an attacker. |
| Orru, Marcialis, Roli, A novel classification-selection approach for the self updating of template-based face recognition systems (Pattern Recognition, 2020) [F] | https://arxiv.org/abs/1911.12688 | Keep the templates near each user's dominant mode to limit update errors. |
| Orru, Micheletto, Fierrez, Marcialis, Are adaptive face recognition systems still necessary? (IPAS 2020) [F] | https://arxiv.org/abs/2010.04072 | Even with deep features, good self-update beats no update. |
| Adaptive biometric systems: review and perspectives (ACM Computing Surveys [M]) [S] | https://dl.acm.org/doi/10.1145/3344255 | Taxonomy; impostor contamination is the open problem. |

## 4. Label-efficient enrollment from video (clustering plus human check)

| Paper (year, venue) | Link | One-line finding |
|---|---|---|
| Otto, Wang, Jain, Clustering millions of faces by identity (TPAMI 2018 [M]) [S] | https://arxiv.org/abs/1604.00989 | Approximate rank-order clustering at scale, unknown number of identities. |
| Sharma, Tapaswi, Sarfraz, Stiefelhagen, Self-Supervised Learning of Face Representations for Video Face Clustering (FG 2019) [S] | https://github.com/vivoutlaw/SSIAM | Track constraints give free training pairs that improve clustering. |
| Tapaswi, Law, Fidler, Video face clustering with unknown number of clusters (ICCV 2019) [S] | https://arxiv.org/abs/1908.03381 | Learns a fixed-radius embedding so the number of people need not be given. |
| Kalogeiton, Zisserman, Constrained video face clustering using 1NN relations (BMVC 2020) [S] | https://www.robots.ox.ac.uk/~vgg/research/c1c/ | Must-link / cannot-link from video plus 1NN relations, no training. |
| Kreutzman, Active learning for annotation and recognition of faces in video (Aalto thesis, 2021) [S] | https://aaltodoc.aalto.fi/items/4067661a-0290-4f61-981a-e7abd02583f7 | Labelling whole clusters with active learning cuts effort by orders of magnitude. |
| Unsupervised Clustering Active Learning for Person Re-identification (arXiv 2021) [S] | https://arxiv.org/abs/2112.13308 | Asking only about representative cluster pairs gives large gains at very low labelling cost. |

The clustering-plus-verification pipeline is well established. A paper whose main claim is "we cluster, a human confirms" is weak. A measured cost/error study is possible but secondary.

## Gap analysis

**Has anyone done error-rate-guaranteed (conformal or risk-controlled) classroom attendance from video? Not found.** No search returned conformal or risk-control work on attendance, on video-based open-set face identification, or on a session-level (track-aggregated) identification decision. Closest neighbours: Khazem 2026 (identity-level FAR bound, 1:1, still images), Xie et al. 2025 (open-set coverage, still images, label sets), classic conformal face recognition (closed-set). The field moves fast (several relevant preprints in the last three months): re-run this search before writing and before submitting.

What is open:
1. A guarantee on the quantity a user cares about: the probability that an absent or unenrolled person is marked present in a session. The literature controls per-probe or per-pair rates.
2. Calibration units that respect dependence (identity, not face or pair), with an honest statement of what the bound covers.
3. Measuring whether the bound survives a new day, a new camera and a new class, i.e. where exchangeability breaks.

Longitudinal drift is **not** a viable angle with this data: the recordings span 10/07 to 25/07 (two weeks), while the aging literature works in months to years. Cross-day variation (W: 11/07, 18/07, 25/07) can be reported as a robustness factor only.

## Recommended angle

**"How much can we certify? Identity-level risk control for session-level open-set attendance from multi-camera classroom video."**

- Loss: per session and per non-enrolled or absent identity, was it marked present (0/1). Secondary: share of present students missed (the price of the guarantee).
- Method: CRC for a single threshold (monotone), Learn-then-Test for the (tau, delta, n_min) rule; calibration unit = identity (all its tracks and sessions pooled). Compare with: hand-frozen rule (current paper), pair/face-level conformal calibration (expected to be anti-conservative), rank-consensus baseline (Pangelinan 2026).
- Study design: (a) within class, split identities; (b) calibrate on one day, test on another (X 15/07 and 17/07; W 18/07 and 25/07); (c) calibrate on some classes, test on the held-out class; (d) camera held out. Report realised risk against alpha in each. The likely and publishable result is where the guarantee holds and where it breaks.
- Data needed is what exists: 4 classes, multi-session, 6 cameras, labels from the review hub.

**Limits to state up front**
- Sample size bounds the claim. With zero observed false marks on n independent identities, the 95% upper bound is about 3/n: n = 100 gives 3%, n = 300 gives 1%. CRC needs n >= 1/alpha - 1 just to be non-trivial. So target alpha = 0.05, perhaps 0.02; 0.001 is out of reach. Count the usable identities per class after labelling before committing.
- Impostor trials against one gallery share that gallery, and people recur across sessions. The bound is conditional on the gallery unless the calibration design varies it.
- Four classes cannot support a guarantee "over new classes" (three calibration classes means only trivial levels). Cross-class is an empirical transfer test, not a guarantee.
- Labels come from embedding clustering with human review, using the same family of embedder as the system under test. Unnamed or unlabelled small clusters can bias the false-mark rate downward. Audit a random sample.
- **Protocol guard:** the confirmatory runs on X/Y/Z/W for the current paper come first, untouched. Any follow-up on the same test sessions is post hoc on seen data: write a second frozen protocol before running it, say so in the paper, and ideally record one or two new classes as the clean test.
- Consent and ethics: check that the existing permission covers a second study.

**Second choice:** a cost/error curve for enrollment from video (human questions asked vs gallery label errors vs attendance errors). Cheaper to run, weaker novelty; check whether the hub answer files give enough to reconstruct effort. Better used as one section of the first paper.

## Novelty plan (discussed 2026-12-27, waiting on the advisor)

- The advisor said the current contribution (a controlled real-world evaluation built from existing components) fits Q3, not Q1. Raising the rank needs a method contribution.
- Candidate: risk-controlled attendance. Choose the acceptance threshold with conformal risk control or Learn-then-Test, so that false attendance (accepting a non-enrolled or wrong person) is at most alpha with a finite-sample guarantee, per class or per camera. No classroom-attendance work found (see above). Data needed already exists (embeddings, other-class negatives, several sessions), with no new labels.
- Timing advantage: labels are not locked and X/Y/Z/W are not replayed, so the method can be pre-declared in the protocol (deviation D3) before any test result is seen. It must be declared before the confirmatory-labels-locked tag.
- Options: (a) add it to the IJIES revision; (b) recommended: submit the IJIES revision on time, then write a second paper with risk control as the main method for a Q1/Q2 venue (e.g. ESWA, PRL, IEEE TIFS). Pre-declare in either case.
- Open questions for the advisor: the IJIES deadline, and (a) or (b).
