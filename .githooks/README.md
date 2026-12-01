# Commit message hook

Git passes the draft message file to `commit-msg`. The Python script reads the file and returns a nonzero exit code if the message lacks a scoped Conventional Commits header, a body or a trailer block with `Spec:` and `Test:`. A header marked with `!` requires a `BREAKING CHANGE:` trailer. This convention applies to contributor-authored module commits. The project uses squash or rebase for integration so each logical change has a complete message.

Enable the convention in a fresh checkout with the two local settings below. The hook only validates the message. It never edits it or creates a commit.

```sh
git config --local core.hooksPath .githooks
git config --local commit.template .gitmessage
```

Run `python3 -B -m unittest discover -s tools -p test_commit.py` to check valid messages, missing bodies or trailers, and breaking changes. [Example commit](../AGENTS.md)
