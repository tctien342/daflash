# DaFlash Panel client

Isolated browser client and fake-DOM fixtures. Neither the management listener nor the built-in Panel is registered by this branch.

```sh
node --test web/panel/tests/*.test.mjs
```

Use Node 24.22 or later. No package install is needed. The bundle fixture uses local temporary files; a compiled HTML document is not checked in.
