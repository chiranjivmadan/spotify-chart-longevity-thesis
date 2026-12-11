# Thesis dashboard — interactive upgrade

This version preserves the validated thesis data and the six-stage research story from the previously reviewed dashboard. It adds a visually distinct **Chart Journey Lab** at `chart-lab.html`, linked from the main header and home screen. The new lab is a hands-on *definition explainer*, **not a prediction interface**.

Visitors can toggle chart presence over 52 weeks, choose three illustrative scenarios, and watch the future weeks 5–52 count (Y52) and re-entry events change. All scenarios are explicitly hypothetical. None of the underlying validated thesis results or aggregate data were altered.

## Opening and hosting

Open `index.html` in a browser. For local interaction testing, follow **Try the chart lab**. The entire folder can be deployed as a static website. For an existing GitHub repository, the proposed path is `dashboard/` so that `dashboard/index.html` is the story and `dashboard/chart-lab.html` is the interactive lab.

## Public-data safeguards

No raw chart rows, lyrics, model weights, secrets, or individual predictions are present. `data/aggregates.js` and `data/source-map.json` were copied unchanged from the reviewed build. The lab uses illustrative browser state only.

## Release checklist

Review the app in a desktop browser and on a real phone before publishing. Preserve the existing repository files by adding only the new `dashboard/` directory, then link it from the main README after confirming a live hosting URL. Publishing to GitHub does not automatically make the dashboard a live web app; GitHub Pages or another static host must be configured separately.