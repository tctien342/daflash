# Packaged Panel document

`panel.html` is the self-contained operator Panel document compiled into the
binary by `src/wire/panel.rs` with `include_str!`. It declares
`<meta name="daflash-panel-api" content="1.0">` and has one inline `<style>` and
one inline `<script>`.

- The listener authorizes exactly those inline blocks by SHA-256 hash in its
  `Content-Security-Policy`. A change to either block must update the CSP
  goldens in `src/wire/panel_tests.rs`.
- The document uses no external resource, no storage API and no `innerHTML`.
  The operator token stays in page memory for one request, the input is cleared
  after use, and status text is written with `textContent`.
- It makes exactly one request, `GET /panel/api/status`. This slice has no
  apply, override or statistics surface.
