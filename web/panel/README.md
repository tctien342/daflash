# Packaged Panel document

`panel.html` is the self-contained operator Panel document compiled into the
binary by `src/wire/panel.rs` with `include_str!`. It declares
`<meta name="daflash-panel-api" content="1.2">` and has one inline `<style>` and
two inline `<script>` blocks: the read model and the page wiring.

- The listener authorizes exactly those inline blocks by SHA-256 hash in its
  `Content-Security-Policy`. A change to the style or either script block must
  update the CSP goldens in `src/wire/panel_tests.rs`.
- The document uses no external resource, no storage API and no `innerHTML`.
  The operator token stays in page memory until the operator disconnects, the
  page is left or the listener refuses it; the input is cleared after use, and
  every value is written with `textContent`.
- It makes one `GET /panel/api/status` request to confirm the credential, keeps the redacted values it answers in one compact line, then polls `GET /panel/api/stats` about once per second while the tab is visible and connected, with at most one request in flight. A failed handshake drops the token because no polling starts.
- A reply that settles after a disconnect, a reconnect or a hidden tab is dropped, and a hidden tab keeps no rows. A request that has not answered within three seconds is abandoned: during the handshake that ends the lifetime, while polling it clears the rows and resumes.
- Stale, unavailable and network answers clear the previous rows and name the cause. Only the listener's one static `unsupported_stats_version` body renders as incompatible; any other rejection, including a malformed error body, renders as unavailable.

- The default output allowance form is enabled only after status confirms a file-backed store and the exact Panel API. `POST /panel/api/apply` carries the unrounded base revision string and one number. It advances the base only on confirmed success and requires reconnect/review after conflicts or a lost reply. Disconnect clears the draft and ignores late replies; it does not undo an accepted change.

## Read model

The first script block is `daflashPanelModel`: pure mapping from one
management-API response to the rows the page shows, plus the one connect
lifetime (status handshake, then the statistics poll), with no DOM, storage or
clock of its own. It preserves the OPS-02 v1 states and values unchanged, keeps
a measured `0` apart from an unknown `null` (rendered "unknown"), and never
renders a `stale`, `unavailable` or incompatible payload.

`node --test web/panel/model.test.mjs` loads that block out of this document and
drives it with scripted responses and timers: both windows' TTFT and ITL
quantiles, the listener's exact unsupported-version body, malformed error
bodies, a hidden tab, a stalled request and a reply that settles after a stop.
It is an offline fixture: no browser, listener, model or device is involved, so
it proves the mapping and the poll contract, not a real rendering.
