# NeuroSafe Cloud Cost and Lifecycle Policy

## 1. Non-negotiable budget rules

NeuroSafe must not create a financial obligation after the Google Cloud Free Trial ends.

- Use only the existing $300 Free Trial credit.
- Do not upgrade or activate a Paid billing account.
- Do not create subscriptions, committed-use discounts, reserved resources, or paid support plans.
- Do not create an always-on virtual machine or a continuously running service.
- Do not create Cloud SQL, GKE, a managed database, static IP addresses, or persistent production storage.
- Do not schedule recurring cloud jobs.
- Do not store the raw EEG datasets in Google Cloud Storage.
- Do not deploy anything until the GitHub code, tests, and documentation are ready and the user approves the deployment step.

The project may use eligible pay-as-you-go cloud resources during the Free Trial only when the expected cost is covered by the remaining credit. The credit is not a reason to spend unnecessarily.

## 2. Google Cloud Free Trial lifecycle

The Google Cloud Free Trial provides $300 of eligible credit for 90 days. Google states that the user is not billed during the Free Trial.

If the user does not upgrade to a Paid billing account when the 90 days pass or the $300 credit is exhausted:
- The Free Trial billing account closes.
- Billing is disabled for the trial project.
- Trial resources are stopped.
- Data stored in cloud resources may be marked for deletion.
- A 30-day recovery period applies before trial resources are permanently deleted.

**Required action:** never click Activate or Upgrade to Paid billing. Before the trial ends, export any required reports, model files, and experiment logs to the user's own computer. Do not rely on trial cloud storage as the only copy.

Official policy: https://docs.cloud.google.com/free/docs/free-cloud-features

## 3. Data location policy

### Raw EEG datasets

- Keep downloaded datasets on the user's own computer.
- Use the repository's ignored local cache folders, such as `.cache/milimbeeg/`.
- Never commit raw EEG recordings to GitHub.
- Do not create a paid Cloud Storage bucket for dataset retention.
- Use participant-selective dataset retrieval instead of downloading complete datasets when the source supports it.

### Research outputs

- Keep source code, configuration, documentation, and small reproducibility metadata in GitHub.
- Keep generated CSV reports, trained models, and large artifacts locally.
- If a temporary cloud job is used later, copy its outputs to the local computer before the trial ends, then delete the temporary cloud resources.

## 4. Allowed cloud usage during the trial

Cloud usage is optional, not a prerequisite for the research milestone.

Possible later use:
- A short-lived CPU-only Cloud Run Job for a specific EEG experiment.
- A temporary build image in Artifact Registry, removed after use.
- A temporary compute resource for a benchmark that cannot reasonably run on the local computer.

Restrictions:
- The first cloud experiments are planned as CPU-only jobs; GPU use is not part of this milestone.
- No service may be left running continuously.
- No recurring scheduler or cron job may be created.
- No cloud resource is created before a cost estimate and explicit approval.
- Do not rely on a billing budget alert as a hard spending cap; alerts notify but do not automatically stop all services.

## 5. Pre-deployment checklist

Before any cloud resource is created:

1. GitHub branch is complete and CI passes.
2. The experiment runs locally on a small participant subset.
3. The expected CPU, memory, runtime, storage, and network usage are estimated.
4. The remaining Free Trial credit and expiry date are checked.
5. The job is designed to run once and terminate.
6. Output files are exported to local storage.
7. A cleanup command or checklist is prepared before launch.
8. The user approves the exact cloud operation.

## 6. Trial-end cleanup checklist

Before the 90-day Free Trial expires:

- Download all required reports and model artifacts to the local computer.
- Verify that the downloaded files open and are complete.
- Delete temporary Cloud Run jobs, images, buckets, disks, VMs, and other billable resources.
- Confirm that no Paid billing upgrade has been activated.
- Keep the GitHub repository as the source of truth for code and documentation.
- Do not expect cloud resources or cloud-stored data to remain available after the trial closes.

## 7. Current decision

**Current status: GitHub-first. No Google Cloud resources are to be created yet.**

Complete the bilateral hand-level dataset adapter, evaluation pipeline, tests, research plan, and cost documentation first. Only then decide whether a short-lived CPU cloud run adds enough research value to justify using any of the remaining credit.
