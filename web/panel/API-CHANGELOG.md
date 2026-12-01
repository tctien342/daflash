# DaFlash Panel API changelog

The required API version for the bundled Panel is declared in
[`api-version.txt`](api-version.txt). This is separate from the engine release,
the HTML content hash, and the active YAML revision. A server must implement
the declared major and at least the declared minor for that major.

## 1.0 — initial declaration

Names the existing same-origin operator status and apply contract:
`GET /panel/api/status`, `POST /panel/api/apply`, and the existing config
revision and per-field outcomes in [INTERFACE.md](INTERFACE.md). This source cut
packages the UI and its declaration only. Server version negotiation, mutation
guarding, built-in serving, and optional override loading are not wired yet.

For a future release with override support, start with that release's pristine
`panel.html` and verify its SHA-256. Compare it to your old pristine template
and your customization; port styling to the new pristine template. Styling
alone does not change the API declaration. If you customized API calls, review
the changelog and test the migrated calls before changing the tag. Save the
complete file to a sibling temporary path and rename it over the selected
override. Keep an unmodified copy of each release template.
