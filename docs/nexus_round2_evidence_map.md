# NEXUS 2026 Round 2: rubric-to-evidence map

| Round 2 criterion | Weight | Existing evidence | Status / gap | Required next action |
|---|---:|---|---|---|
| User needs | 15% | WHO assistive-technology evidence; target-user and stakeholder definition; provisional requirements | **Partial.** No primary interviews, survey, observation or usability dataset is present in the repository | Conduct and document genuine expert/stakeholder feedback or a formative usability test with consent; state sample and method |
| Evidence base | 15% | PhysioNet 450-trial participant-disjoint baseline; 900-window abstention study; 2,000-scenario synthetic experiment; dataset documentation | **Strong but bounded.** Protocols are different and must remain separate; small pilot | Preserve source CSV/JSON files, explain denominators and add participant-level analysis |
| Design and creativity | 20% | Confidence-aware SafetyGate, three decisions, hard context overrides, audit trail, robot simulation | **Implemented in software.** The contribution is system integration and measurable reject-option trade-offs, not a new EEG algorithm | Add a clean architecture diagram and a matched direct-vs-gated demo |
| Technical feasibility | 20% | Python package, Streamlit dashboard, deterministic simulator, ROS 2/Gazebo code, automated tests | **Partial.** Physical robot and live EEG are not verified; graphical Gazebo run needs a captured demonstration | Run the documented Gazebo environment and save video/logs; keep hardware optional |
| Testing and impact | 20% | Offline EEG results; synthetic software tests; SafetyGate tests; branch CI | **Partial.** No patient/caregiver user study; held-out false-motion remains 14.0%; correct movement output falls to 12.2% | Add a user-facing formative test and improve/report the risk-coverage trade-off without tuning on test data |
| Presentation and Q&A | 10% | Results and architecture are documented in the repository | **In preparation.** English presentation, demo video and Q&A rehearsal need finalization | Use the Round 2 deck, show the failure case as well as the success case, rehearse a 5-7 minute script |

## Submission files required by the portal

1. **BCTD / Progress Report:** one English PDF, A4, Times New Roman 12, 1.5 spacing, consistent APA references, numbered figures/tables and source captions.
2. **SLIDE / Presentation:** one English PDF or PPTX for a 5-7 minute presentation and approximately 5 minutes of Q&A.
3. **MINH_CHUNG / Evidence:** up to five files, each no more than 20 MB. Recommended: one evidence-index PDF, one short demo MP4, one source/results ZIP or repository-link PDF, and genuine user-research evidence when collected.

## Critical integrity checks before upload

- Do not claim patient testing, caregiver interviews, a live EEG stream, a physical robot test or clinical impact unless the team has real evidence.
- Do not combine 450, 900, 60 and 2,000 into one dataset or one accuracy result.
- Label the 2,000 scenarios as synthetic.
- Label the 900-window result as offline cue-aligned evaluation.
- Label the 60-window Limb Lab result as one-participant supplementary replay.
- The manual communication board is not controlled by EEG and requires explicit confirmation.
- The upper-limb digital twin is supplementary and does not change the registered mobile-robot scope.
- No ISO compliance or medical-device status is claimed.
- Confirm the final team list and each member's actual contribution.
- Add the mentor's actual comments and actions to the Research Log. Do not invent feedback.
