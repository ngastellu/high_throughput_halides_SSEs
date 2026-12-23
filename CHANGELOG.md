# Release notes

## 1.0.0 — initial publication

- First public release of the scripts that accompany the article (publication companion, no active maintenance; see `README.md`).
- **Compatibility:** research code written for a SLURM/MPI cluster; dependency versions are not pinned (see `requirements.txt`).
- **Security:** no credentials or internal paths are stored in the scripts; the Materials Project key is read from the `MP_API_KEY` environment variable.
- **Known limitations:** see the "Reproducibility notes and known limitations" section of `README.md` (re-implemented structure matcher, unseeded molecular dynamics, hard-coded study constants).
- **Migration:** not applicable.
