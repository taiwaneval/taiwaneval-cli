# Publishing taiwaneval-cli

Use [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
Before the first upload, configure a pending publisher on the PyPI account
that should own the project. Use project `taiwaneval-cli`, owner `taiwaneval`,
repository `taiwaneval-cli`, workflow `publish.yml`, and environment `pypi`.
No stored PyPI token is needed.

Release context-tw 1.1.0 on PyPI first. Verify the project owner and the
published wheel against the approved Context-TW build. The initial PR and
manual checks install the runner from its pinned Git commit. Release checks
resolve context-tw from PyPI. When updating the runner, update its version,
the matching Git revision and the dataset pin together.

1. Run **PyPI distribution** manually for a build-only rehearsal. Pull
   requests also build and test without uploading to PyPI.
2. Review the source change, licenses and archive contents. After merge,
   publish a stable GitHub Release from the reviewed main commit. Use
   `v0.1.0` for the first release. The tag must match the version in
   `pyproject.toml` with a leading `v`. A tag push alone cannot publish.
3. Compare the release job's SHA-256 sums with the downloaded distributions
   artifact and inspect its contents. Approve the protected `pypi` job
   only for the intended commit. Prereleases skip the upload.
4. Verify the [PyPI project](https://pypi.org/project/taiwaneval-cli/)
   and test the released version in a fresh Python 3.12 environment.

```sh
python -m pip install 'taiwaneval-cli[all]==0.1.0'
python -m pip check
taiwaneval eval --help
```
