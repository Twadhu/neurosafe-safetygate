# Dataset verification addendum: hands-first scope

This addendum records the dataset facts relevant to the approved bilateral virtual-hand research plan. The data sources serve different experiments and must not be pooled into one unsupported label space.

## 1. Core hand datasets

### PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB)
- 109 volunteers in the dataset.
- 64 EEG channels sampled at 160 Hz.
- Runs 4, 8, and 12 are the imagined unilateral fist task runs used by the current project baseline.
- These runs support rest and left/right imagined fist movement when event labels are interpreted with the run context.
- The same event codes have different meanings in bilateral hand/foot runs. Never map T1/T2 without checking the run.
- No individual finger classes or continuous finger-joint kinematics are supplied.
- Dataset: https://physionet.org/content/eegmmidb/1.0.0/

### BCI Competition IV-2a / BNCI 2014-001
- 9 participants, 22 EEG plus 3 EOG channels, 250 Hz, two sessions.
- Four imagery classes: left hand, right hand, feet, and tongue.
- Use for left/right hand-selection benchmarking; retain the four-class task when reproducing the full benchmark.
- Does not provide individual finger classes or continuous hand-joint trajectories.
- Dataset: https://nemar.org/dataset/nm000139

### CMU individual-finger EEG-BCI dataset (Ding et al., 2025)
- Figshare DOI: https://doi.org/10.1184/R1/29104040, version 2.
- The public Figshare page reports a total download size of approximately 502.77 GB.
- The main study reports 21 right-handed, able-bodied participants who completed the study. Sixteen participants completed additional sessions.
- The Methods describe 49 recruited participants, 10 withdrawals, and 18 exclusions before the final 21-participant cohort. The included participants were screened for prior BCI experience and offline performance. This is a selected cohort, not an unselected population sample.
- EEG was recorded with a 128-channel BioSemi cap at 1024 Hz.
- The finger tasks cover the dominant right hand and four labelled fingers: thumb (1), index (2), middle (3), and pinky (4). There is no ring-finger class.
- The published class subsets are binary thumb versus pinky (1, 4), three-class thumb/index/pinky (1, 2, 4), and four-class thumb/index/middle/pinky (1, 2, 3, 4).
- The dataset includes motor execution (ME) and motor imagery (MI), offline and online sessions, and real-time finger-decoding outputs. Keep MI and ME separate in NeuroSafe.
- The study reports online MI accuracies of 80.56% for its two-finger task and 60.61% for its three-finger task after subject-specific training/fine-tuning. These are results from the study's selected participants and its online protocol, not expected NeuroSafe performance or cross-participant results.
- The dataset is licensed CC BY-NC 4.0. Do not commit the data to this MIT-licensed code repository or use the data commercially without permission or an appropriate license.
- The authors' separate decoding-code repository is MIT-licensed: https://github.com/bfinl/Finger-BCI-Decoding
- Data page: https://doi.org/10.1184/R1/29104040
- Paper: https://doi.org/10.1038/s41467-025-61064-x

### MOVING2024
- 11 healthy participants, one session each.
- 32 dry EEG channels at 500 Hz, plus 3 miscellaneous channels in the acquisition description.
- Right-hand tasks: open/close, wrist rotation, and finger tapping, with rest.
- The protocol contains separate motor-imagery and motor-execution phases and synchronized Virtual Glove hand-kinematic tracking.
- Use motor-imagery data for intent decoding. Keep execution phases separate.
- Use verified synchronized glove trajectories as continuous targets only after checking timing, coordinate definitions, units, and missing samples.
- The action order is fixed within blocks and rest has more trials than each movement class. Random trial-level splitting alone does not remove sequence/order confounding.
- It is a right-hand dataset; it does not validate detailed left-hand gesture decoding.
- Dataset: https://nemar.org/dataset/nm000293
- Original paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11359383/

### Random and Sequential Order Finger Motor Imagery
- 20 participants.
- 65 recorded channels: 62 EEG, 2 reference, and 1 marker channel.
- Sampling rate: 512 Hz.
- Cue markers distinguish thumb, index, middle, ring, and pinky finger classes.
- Random and sequential cue-order blocks allow cue-order transfer experiments.
- Supports five-class finger imagery classification; it does not itself establish continuous joint-angle prediction or simultaneous independent five-finger actuation.
- Dataset: https://nemar.org/dataset/on008446

## 2. Optional external robustness dataset

### MILimbEEG
- 60 participants, 16 dry EEG channels, 125 Hz, and more than 8,680 four-second recordings.
- Includes left/right hand closing and left/right foot movement labels.
- The NEMAR participant metadata lists only two amputee participants. Any amputee subgroup analysis must therefore be labelled exploratory and must not be generalized to the amputee population.
- Keep this as optional robustness evidence, not the main source for detailed finger control.
- Dataset: https://nemar.org/dataset/nm000328

### BCI Competition IV-2a implementation details
- The official competition archive is a 420 MB GDF download.
- The dataset contains 9 participants, 22 EEG plus 3 EOG channels, and 250 Hz sampling.
- Event 769 is left hand, 770 is right hand, 771 is feet, and 772 is tongue. Event 1023 marks a rejected trial.
- NeuroSafe's initial hand-selection loader uses only A01T.gdf through A09T.gdf, the labelled training-session files. The E-session files do not contain true class labels and are not used for supervised scoring.
- The current loader selects left/right cues, excludes trials with a 1023 marker inside the nominal trial interval, applies an 8-30 Hz filter, and epochs 0.5-2.5 seconds after the cue. This is NeuroSafe's declared preprocessing choice, not a claim of exact reproduction of every competition baseline.
- Official download page: https://www.bbci.de/competition/iv/download/
- Dataset description: https://www.bbci.de/competition/IV/desc_2a.pdf

## 3. Recommended experiment-to-dataset mapping

| Experiment | Primary data | Secondary data | Output claim allowed |
|---|---|---|---|
| Left/right hand selection | PhysioNet EEGMMIDB | BCI IV-2a | Participant-disjoint hand laterality decoding on the tested datasets |
| Open/close gesture | MOVING2024 imagery | MILimbEEG hand closing for a separate task | Recognition of the dataset's labelled hand action |
| Wrist rotation | MOVING2024 imagery | None identified in this plan | Recognition of the MOVING wrist-rotation class |
| Finger tapping | MOVING2024 imagery | Finger imagery dataset for a separate task | Recognition of the dataset's finger-tapping or finger-cue labels, not interchangeable tasks |
| Individual-finger MI/ME | CMU Figshare dataset | None required initially | Right-hand thumb/index/middle/pinky classification under the selected study protocol |
| Five-way finger imagery including ring | on008446 | None required initially | Classification of the five cued finger classes in that separate dataset |
| Continuous hand kinematics | MOVING2024 synchronized Virtual Glove | None until another validated paired dataset is found | Kinematic prediction only if target synchronization and units are verified |

## 4. Required pre-training verification

For every selected version:
1. Pin dataset version, DOI, license, and citation.
2. Inspect participant and session metadata.
3. Verify channel names, sampling rate, units, reference, and event markers.
4. Count trials per participant, session, condition, and class.
5. Keep motor imagery and motor execution phases distinct.
6. Check sequence order and class imbalance.
7. For continuous kinematics, verify EEG-to-glove timestamp alignment, units, missing values, and coordinate conventions.
8. Save the manifest and loader-validation output with each experiment.
9. Record exclusions and reasons.
10. Do not infer left-hand, finger, or continuous trajectory labels absent from the source data.

## 5. Sources

- PhysioNet EEGMMIDB: https://physionet.org/content/eegmmidb/1.0.0/
- BCI IV-2a / BNCI 2014-001: https://nemar.org/dataset/nm000139
- MOVING2024: https://nemar.org/dataset/nm000293
- MOVING2024 paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11359383/
- CMU individual-finger EEG-BCI dataset: https://doi.org/10.1184/R1/29104040
- CMU paper: https://doi.org/10.1038/s41467-025-61064-x
- Finger Motor Imagery: https://nemar.org/dataset/on008446
- MILimbEEG: https://nemar.org/dataset/nm000328
