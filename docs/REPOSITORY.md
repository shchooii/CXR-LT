# Repository retention and migration

## Retention policy

- Keep training/evaluation code, tests, configuration, dependency locks, and
  backbone metadata in Git.
- Keep all experiment-plan versions and analysis scripts at their current
  paths so existing commands and imports continue to work.
- Keep datasets, checkpoints, caches, logs, prediction arrays, local
  environments, and credentials on disk, outside Git.
- Keep the entire `reports/` tree local while the manuscript is unfinished.
  This includes manuscript sources, paper-specific Python utilities, figures,
  analysis tables, and handoff bundles. Git is not a backup of these files.
- Keep `local_archive/` local. During cleanup, the 11 already-deleted tracked
  files were copied from the existing HEAD into
  `local_archive/pre_cleanup_head/`, preserving their last committed contents.
  The archive README records the source commit. Earlier uncommitted deleted
  contents cannot be recovered from that commit.

No runtime source was moved or reformatted during this cleanup. Experiment
manifests hash source files, and a cosmetic source edit can change run identity.
The old README introduction/results are preserved in `docs/UPSTREAM.md`; they
describe CheXFusion, not results claimed for this work in progress.

`.gitignore` does not automatically untrack existing files. The export helper
explicitly excludes ignored tracked files as well, including the old `.idea/`
entries. It also skips missing files and excludes `.git` history. It never
modifies the original repository's index, branches, remotes, or files.

## Start a separate repository

The target should be an empty, standalone repository at
`https://github.com/shchooii/CXR-LT.git`. Its remote contents have not been
verified. The commands below deliberately do not force-push; if the target
already has commits, inspect them before proceeding.

Run from the original `CheXFusion` directory. `../CXR-LT` must not already exist;
choose another new sibling directory if necessary.

```bash
python3 scripts/export_source_snapshot.py ../CXR-LT --dry-run
python3 scripts/export_source_snapshot.py ../CXR-LT
cd ../CXR-LT
git init -b main
git config user.name "shchooii"
# Replace this with an email connected to YOUR GitHub account.
git config user.email "YOUR_GITHUB_VERIFIED_EMAIL"
git add .
git diff --cached --stat
git diff --cached --check
git -c commit.template= commit -m "Initial CXR-LT research code"
git log --format='%h %an <%ae> | %cn <%ce>%n%B'
git remote add origin https://github.com/shchooii/CXR-LT.git
git push -u origin main
```

The first commit is a snapshot with no parent commits from the fork. Use your
own author/committer identity and omit `Co-authored-by` trailers. This avoids
importing other authors into the new Git history. The upstream copyright and
source acknowledgements remain in `LICENSE` and the documentation.

GitHub associates contributions with commit authors and linked emails; see
[GitHub's contributor documentation](https://docs.github.com/en/repositories/viewing-activity-and-data-for-your-repository/viewing-a-projects-contributors).
Existing remote history, other branches, and later commits can still affect
who appears as a contributor. Merely changing `origin` in the original clone
would retain its existing history.

The export is a separate working copy: the original data, environments,
manuscript, logs, historical Git history, and checkpoints remain in
`CheXFusion`. New edits there require another deliberate copy; the two folders
are not automatically synchronized.
