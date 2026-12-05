# NeuroSafe SafetyGate: user-research plan for NEXUS Round 2

## Status

This document is a **research plan**. As of 5 December 2026, the repository contains no verified primary interviews, caregiver survey, patient observation or user-usability dataset. Do not report the activities below as completed until the team has conducted them and retained evidence.

## Research purpose

Check whether the proposed safety behaviour, feedback and operator workflow address practical concerns for people who may use assistive mobility technology and the people who support them.

## Stakeholder groups

1. People with mobility limitations who use or may use assistive mobility technology.
2. Caregivers or family members who support daily mobility and safety.
3. Rehabilitation, occupational-therapy or assistive-technology professionals.
4. Robotics/automation operators who configure and supervise the prototype.

Do not assume one interface or one access method fits every person. The American Speech-Language-Hearing Association notes that communication aids and strategies should be selected around the person's abilities and context. The current communication-board prototype is only an optional manual interface and is not part of the EEG command validation.

## Ethics and access

- Ask the PTIT mentor or relevant institutional contact whether approval is required before recruiting participants or collecting data.
- Obtain informed consent and explain that the prototype is a software simulation, not a medical device.
- Do not connect a homemade EEG circuit to a participant.
- Do not ask participants to rely on the prototype for real mobility, care or emergency communication.
- Do not collect medical records, diagnoses, identifiable health information or unnecessary personal data.
- If appropriate target users are not accessible within the Round 2 period, conduct a clearly labelled expert review or student formative test. Do not describe proxy participants as patients or target-user representatives.

## Suggested method

### A. Short semi-structured expert interview

Target: 2-4 relevant professionals or caregivers, if available and approved.

Suggested questions:
1. In what situations do mobility-assistance users most need a robot or powered mobility aid?
2. What could go wrong if an assistive robot receives an incorrect or delayed command?
3. Which failures should cause an immediate stop rather than a slower movement?
4. What feedback should a user or caregiver see after a command is accepted, restricted or rejected?
5. What existing emergency-stop, supervision or communication procedures must remain available?
6. What would make a simulated prototype credible enough to justify a later supervised pilot?

Record date, stakeholder role (not name unless consented), method, consent status, anonymized notes, themes and resulting design changes.

### B. Formative interface task test

Target: 5-8 volunteer students or staff for interface usability only, if approved. These participants are not substitutes for disabled users.

Tasks:
1. Start the dashboard and locate the robot-safety overview.
2. Identify the difference between EXECUTE, RESTRICT and SAFE_STOP.
3. Replay a normal command and a low-confidence command.
4. Find the reason why an obstacle or stale command causes a stop.
5. Export the event audit log.

Record:
- task completion (success/failure);
- time to complete each task;
- number of navigation or interpretation errors;
- whether the participant correctly explains the three SafetyGate states;
- one open-ended improvement suggestion.

Do not infer clinical usability or patient benefit from this proxy test.

## Analysis plan

Summarize counts and medians for task completion/time where appropriate. Group qualitative comments into themes such as safety understanding, clarity of feedback, trust, accessibility and supervision. Link each theme to a concrete design change. Preserve negative feedback and failed tasks.

## Evidence to retain

- approved recruitment/consent wording;
- anonymized participant or expert codes;
- date and method;
- blank interview guide and task script;
- completed anonymized notes or raw task records;
- a small summary table;
- the code commit or screenshot showing any resulting design change.

## Report wording

Until real data are collected, use: **"A secondary-source review informed provisional user requirements. Primary user validation is planned and has not yet been completed."**
