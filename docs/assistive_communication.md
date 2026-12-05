> **NEXUS 2026 scope note (5 December 2026):** The registered contest project remains the confidence-aware SafetyGate for an assistive mobile robot. This document describes a supplementary research direction. It is not the primary NEXUS Round 2 scope and must not replace the registered project unless the organizer has given written approval for a major scope change.

# Assistive communication prototype

The board explores how a person with limited speech can communicate a short request to
someone nearby. Augmentative and alternative communication includes low-tech picture
boards as well as digital tools. The means of access should be chosen around the
person's preferences and abilities. See [ASHA's communication aids](https://www.asha.org/practice/communication-access/communication-aids/).

## Try the workflow

1. Run `streamlit run app/dashboard.py` from the repo root after installing `.[dashboard]`.
2. Open **Assistive Communication** from the existing dashboard. Choose English, Arabic, or Vietnamese.
3. In **Comfort**, choose a phrase such as **Please help me change position**. The board shows a preview.
4. Choose **Confirm message** to display that phrase to the person nearby. **Clear selection and display**
   resets the board message. Changing groups clears old selections.
5. Open **Offline EEG research** to inspect a recorded prediction and compare proposed choices.

The manual board keeps its current choice in the browser session. It shows messages to
someone nearby and has no outbound alert or record storage. A user requiring urgent help
should use the existing assistance or nurse-call channel. The computer, accessibility
settings, and choice of language can be adjusted for the individual with a specialist.

## Measured on the original dataset

The replay uses the committed [pilot predictions](../reports/eeg-command-steering-pilot/trials.csv)
from 900 test windows across 10 held-out participants. The input is the saved classifier output
for each window. For the demonstration, left/right fist imagery map to two *candidate* options,
and rest maps to holding. These cues do not indicate that a person intended a real care message.

| Metric | Direct suggestion | SafetyGate at 0.80 |
| --- | ---: | ---: |
| Suggestion during rest | 246 / 450 | 11 / 450 |
| Correct candidate on movement cues | 149 / 450 | 16 / 450 |
| Wrong candidate on movement cues | 126 / 450 | 11 / 450 |
| Hold on movement cues | 175 / 450 | 423 / 450 |

The board only considers an `EXECUTE` decision eligible for a research suggestion.
A restrictive decision, emergency stop, lost communication, or invalid prediction keeps it held.
Suggestions produced during replay are displayed in a separate research tab. Board messages
still require manual confirmation. No replay scenario triggers an alert or robot movement.

The original CSV supplies the top class and score. The remaining mass is distributed evenly
over the other two classes. This is a maximum-entropy reconstruction given the top score,
rather than the original full posterior. The 0.80 threshold is the existing SafetyGate default
and was not fitted to this replay. The restrictive threshold is 0.60 and the entropy limit is 0.95.
These settings favor holding and miss most intended movement cues. The replay measures a
software decision policy. It does not establish communication accuracy, usability, or safety
for patients or support use as the only communication channel.

Data source: Gerwin Schalk, [EEG Motor Movement/Imagery Dataset v1.0.0](https://doi.org/10.13026/C28G6P),
PhysioNet. The original dataset uses the [ODC Attribution License](https://physionet.org/content/eegmmidb/view-license/1.0.0/).

## Reproduce and continue

From the repo root:

```bash
pytest tests/test_assistive_communication.py
```

The next evaluation can measure time to select and confirm, correction frequency, and whether
the recipient understands the message, with specialist input and the individual's established
communication method available. Keep this usability evaluation separate from any EEG study.
Any patient or headset study needs a prospective protocol, appropriate approvals, and participant consent.
