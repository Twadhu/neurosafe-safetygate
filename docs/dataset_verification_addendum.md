# Dataset verification addendum

This addendum records the exact dataset properties checked during the December 2026 research review. Use it to update the main proposal and data-loader acceptance checklist.

## Verified details

- **MILimbEEG / NEMAR nm000328:** 60 participants, 16 dry EEG channels, 125 Hz, over 8,680 four-second recordings. NEMAR's participant metadata lists 2 amputees: both upper limbs and right lower limb below the knee. The cohort is mixed, mostly healthy. Do not claim a large amputee cohort: the amputee-specific sample is only two people. Classes include left/right hand closing and left/right dorsal/plantar foot flexion, plus rest. Dataset page: https://nemar.org/dataset/nm000328
- **MOVING2024 / NEMAR nm000293:** 11 healthy participants; 32 dry EEG channels plus 3 miscellaneous channels at 500 Hz. The task labels are rest, open/close, wrist rotation, and finger tapping, with motor imagery and motor execution phases. Virtual Glove kinematics are synchronized. It is a right-hand task, not a bilateral independent-finger prosthesis dataset. Dataset page: https://nemar.org/dataset/nm000293
- **Finger Motor Imagery / NEMAR on008446:** 20 participants, 65 channels (62 EEG, 2 reference, 1 marker) at 512 Hz. The cue markers distinguish thumb, index, middle, ring, and pinky finger imagery in random and sequential cue-order blocks. It is suitable for finger-class experiments, but does not by itself establish continuous finger-joint trajectories or independent simultaneous finger control. Dataset page: https://nemar.org/dataset/on008446
- **Cho et al. 2017 / NEMAR nm000245:** an additional candidate with 52 healthy participants performing left/right kinesthetic finger-movement imagery, 64 EEG and 4 EMG channels at 512 Hz. This is not the same as five independently labelled finger classes. Dataset page: https://nemar.org/dataset/nm000245
- **PoloHortiguela2025 / NEMAR nm000302:** 6 healthy participants, two sessions (static and moving exoskeleton), 28 EEG plus 4 EOG channels at 250 Hz. Labels are rest and a combined motor-imagery task for dominant-foot ankle dorsiflexion/plantarflexion. The labels do not distinguish dorsiflexion from plantarflexion as separate classes. Dataset page: https://nemar.org/dataset/nm000302
- **BNCI 2014-001 / BCI Competition IV-2a:** 9 healthy participants, two sessions, 22 EEG plus 3 EOG channels at 250 Hz, four imagery classes: left hand, right hand, feet, and tongue. Dataset page: https://nemar.org/dataset/nm000139

## Consequences for the experiment

1. Use MILimbEEG for separate left/right hand and foot movement class experiments, but report amputee-subgroup findings as exploratory only because n=2.
2. Use MOVING2024 for right-hand open/close, wrist rotation, finger tapping, and synchronized glove-kinematic experiments. Report imagery and execution separately.
3. Use on008446 for five-way finger imagery classification. Do not call this continuous prosthesis control.
4. Use nm000302 for rest-versus-ankle-imagery detection, not a two-way dorsiflexion-versus-plantarflexion classifier.
5. Use BNCI 2014-001 as a widely used four-class benchmark, not as evidence for finger or independent leg control.
6. Before training, inspect the actual event files and subject/session metadata, verify licenses and citations, and test loader output counts against the dataset manifest. Never infer a label that the dataset does not encode.

## Sources

- NEMAR MILimbEEG: https://nemar.org/dataset/nm000328
- NEMAR MOVING2024: https://nemar.org/dataset/nm000293
- NEMAR Finger Motor Imagery: https://nemar.org/dataset/on008446
- NEMAR Cho et al. 2017: https://nemar.org/dataset/nm000245
- NEMAR ankle imagery: https://nemar.org/dataset/nm000302
- NEMAR BNCI 2014-001: https://nemar.org/dataset/nm000139
