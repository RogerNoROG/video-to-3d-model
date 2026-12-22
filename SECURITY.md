# Local security

## Local viewer

Run the API and viewer on loopback. The supplied launcher uses ports 8000 and 5500. The viewer serves video_upload.html and GLB previews within storage. Keep the API private. Browser origin checks do not authenticate local processes. Run one API worker per storage directory because the project locks are process-local.

The assistant sends project context to the selected endpoint. Use only trusted HTTPS providers or a loopback service, without redirects. Save settings once to clear a key persisted by an older viewer. Enter the key again after refreshing the page. Do not put secrets in the endpoint URL.

Run `python -m unittest discover -s tests` with the API dependencies. The tests use temporary storage and mock the 3D pipeline.

## Commit checks

Install Python 3 and Gitleaks 8.30.1, then run `git config --local core.hooksPath .githooks` in a fresh clone after reviewing existing hooks. The optional pre-commit hook checks staged paths and scans staged changes with redaction. It requires Gitleaks. Keep a separate review for personal data and generated assets.
