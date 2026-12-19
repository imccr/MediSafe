# Frontend changelog

## 2026-12-17

- Redesigned the interaction checker with a calmer clinical-research visual style, responsive layouts, clearer hierarchy, and system-font fallbacks.
- Clarified pair counts, model-score ordering, the display threshold, and the difference between an interaction prediction and a severity estimate.
- Reworked result details and below-threshold states; made pair-detail selection a keyboard-accessible button and surfaced medicine-search errors.
- Kept existing API calls and response fields; added no frontend dependencies.
- Design cues were informed by the [NHS Service Manual design system](https://service-manual.nhs.uk/design-system), particularly its focus on clear, accessible service patterns.
- Removed the misleading About anchor before replacing it with dedicated informational routes.
- Removed research/prototype wording from the presentation UI while retaining clear model-error and medical-use cautions.
- Removed the remaining NLEM header badge for a cleaner presentation header.
- Moved the safety warning directly below the medicine checker and limited the footer to a copyright notice.
- Added working About, How it works, and Data & coverage pages with hash-based navbar navigation.
- Added a manual light/dark theme toggle that persists the selected theme in the browser.
- Reworked informational pages from feature cards into editorial headings and descriptive sections.
- Aligned informational page width and heading spacing with the interaction checker.
- Kept a shared content height across informational routes to prevent the footer from shifting.
- Simplified the checker landing area using the remote UI’s concise layout; retained the medical safety warning.
- Updated the main navigation to Check, session-only History, Drug list (NLEM), and About; grouped How it works and Data & coverage within About.
- Added an in-memory recent-check history with result restoration and clear-history controls; no patient identifiers or persistence are used.
- Added a searchable mapped-NLEM directory that can add and remove medicines in the pending checker selection.
- Right-aligned the navbar links and replaced the theme text with a sun/moon icon button, retaining its accessible label and tooltip.
- Reworked the checker into an ink-blue workbench with medicines on the left and a dedicated pair-review area on the right, stacked on mobile.
- Replaced selection chips and result cards with flatter rows; moved pair details inline and instructions into an expandable section while preserving safety guidance.
- Added self-hosted IBM Plex Sans (SIL Open Font License), larger supporting text, underline navigation, and coordinated light/dark palettes without adding dependencies.
- Kept History and the NLEM directory as aligned lists; corrected the About limitations anchor and exposed medicine-search combobox relationships.

## 2026-12-17 (empty review state)

- Replaced the empty Pair review table header with a centred dashed placeholder; removed the About-page link row and the dashboard "How it works" panel.

- Result rows and pair details hide the model score, interaction label and DrugBank record when the interaction model is not loaded (severity-only mode).

- Replaced the stacked result cards with a three-column table (Medicine pair, Severity, Interaction; the interaction shows a dash until the interaction model is loaded). Removed the Score, DrugBank record and Details panel; stacks on screens ≤760px.
- Added 20-item pagination to the NLEM drug directory, with accessible previous/next controls, result ranges, and automatic reset when the search query changes.
- Made the interaction table identify model descriptions as predicted, added a visible severity-only mode notice, and made development/production API targets configurable without code changes.

## 2026-12-18

- Severity badges that come from the interaction-type fallback show a `*` and a tooltip explaining it is the typical DDInter severity for that interaction type, not pair-specific.

## 2026-12-19

- Keep embedding-method details in the API only; TxGNN-only severity badges show the plain severity label without an extra marker or technical tooltip.
