# NeuroSafe SafetyGate: Round 2 research log

**Purpose:** preserve dated, verifiable project progress. This log is reconstructed from repository records and existing team execution plans. It is not a substitute for the team's actual weekly meeting notes. No mentor feedback is invented.

| Date / period | Objective | Work evidenced in repository | Evidence / trace | Difficulty or limitation | Mentor feedback | Next action |
|---|---|---|---|---|---|---|
| 22 Nov 2026 | Establish the Python project and core research repository | Repository created; core SafetyGate, EEG pipeline, simulation, documentation and tests developed through the main branch | GitHub repository history: https://github.com/Twadhu/neurosafe-safetygate | Initial pilot evidence is limited to a small participant subset | Not recorded in repository; team must add actual feedback | Freeze the registered mobile-robot research question and document exact experiment protocols |
| 2 Dec 2026 | Explore hand-level research extensions and dataset feasibility | Hands-first architecture and MILimbEEG loader/evaluation support were documented; the research note explicitly says no real MILimbEEG result is claimed until the data experiment is run | Branch `research/hands-only-cloud-ready`; PR #1 merged; `docs/milimbeeg_dataset_guide.md`; `docs/prosthetic_bci_research_plan.md` | This extension is not the registered NEXUS mobile-robot scope; real MILimbEEG evaluation remains pending | Not recorded in repository | Keep this as a supplementary research direction unless the organizer approves a major scope change |
| 3 Dec 2026 | Build a visual robotics demonstrator | Interactive 3D bilateral upper-limb Robotics Studio, kinematics, replay, tests and documentation added | PR #3 commits beginning `3fe98404`; GitHub Actions CI run 94 passed on the PR head | Supplementary upper-limb visualization; not a physical prosthesis and not the registered mobile robot | Not recorded in repository | Preserve as an optional visual testbed and keep the mobile robot as the primary contest scope |
| 4 Dec 2026 | Add an accessibility-oriented interface and port Limb Lab v4 into Python | Manual English/Arabic/Vietnamese communication board with preview and explicit confirmation added; Limb Lab v4 text/joint/EEG replay modes ported into the existing Python Robotics Studio | PR #2 commit `d1dc66c5`; PR #3 head `80f3927c`; PR #2 CI run 92 and PR #3 CI run 94 passed separately | Communication board is manual, not EEG-controlled; its offline EEG replay is not a user study. Limb Lab is one-participant supplementary replay | Not recorded in repository | Integrate code without merging unrelated experiment metrics; run CI on the combined branch |
| 5 Dec 2026 | Align the project to NEXUS Round 2 and prepare the evidence package | Project scope, rubric map, experiment registry, user-research plan and AI declaration draft prepared in the consolidation branch | Branch `feature/nexus-round2-consolidated`; this document and linked Round 2 files | Primary user research, mentor feedback and a recorded end-to-end Gazebo demo are not yet evidenced | Team must enter actual mentor comments and actions | Collect genuine feedback, capture the primary mobile-robot demo, freeze report and slides |

## Weekly meeting record template

For each actual meeting, append a row with:

| Date | Attendees | Weekly objective | Completed tasks | Evidence links | Blockers | Actual mentor feedback | Agreed action / owner / due date |
|---|---|---|---|---|---|---|---|

## Team contribution record to verify

The internal team plan assigns:
- **Abdullah Faisal Abdo Othman Abbas:** team leader, principal student researcher and system integrator; research question, EEG workflow, SafetyGate, integration, analysis, repository and scientific defense.
- **Lasmino Carlitos Mussa:** EEG data, machine learning and research-validation support; dataset audit, preprocessing, CSP-LDA baseline, metrics, calibration and leakage review.
- **Sithija Sulakshana Dikmadugodage:** physical robot and embedded-systems support; mobile platform, firmware, sensor and emergency-stop design, BOM and hardware tests.
- **Khamsingouthaihueng:** Vietnamese communication with organizers and presentation logistics.

These are planned responsibility boundaries from the team's internal plan. Before submission, update each row to show the member's **actual completed contribution and evidence**. Do not claim that planned hardware work has been completed without the circuit, firmware, photos and test logs.
