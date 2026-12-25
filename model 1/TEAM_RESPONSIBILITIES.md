# SAGE-EDGE Team Responsibilities

This file records the current ownership split for the SAGE-EDGE project.

## Santosh — UI and customization

Santosh owns the user interface and user-facing customization work, including:

- Dashboard layout, interactions, visual styling, and usability.
- User-facing settings and customization options, including the dashboard theme configuration.
- Keeping the UI aligned with the data and capabilities exposed by the backend.
- Updating relevant UI documentation when behavior or settings change.

Primary area: `dashboard/`.

## Janet — model accuracy and feature development

Janet owns model improvement and model-focused feature work, including:

- Improving model accuracy and evaluating the effect of training or model changes.
- Adding the project files and code needed for new model capabilities and other agreed features.
- Updating model artifacts, candidate registration, and related results or documentation when needed.
- Coordinating changes to shared APIs or data contracts with Santosh before changing their behavior.

Primary areas: `core/`, `artifacts/`, `scripts/`, and model-related parts of `sage_edge/`.

## Shared handoff

- Keep changes within `version 1/` and describe the purpose of each change in the commit message.
- When a change affects both the dashboard and model/backend behavior, agree on the data shape and expected behavior before implementation.
- Include a short handoff note with what changed, how to run or view it, and any known follow-up work.
- Update the relevant documentation so the next person can continue without relying on chat history.
