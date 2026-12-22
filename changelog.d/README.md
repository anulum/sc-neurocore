<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — How to record an unreleased change -->

# Changelog fragments

Every change a user or operator would notice is recorded here as one file, in the commit that makes the change. At a
release, [towncrier](https://towncrier.readthedocs.io/) writes the fragments into `CHANGELOG.md` as the section of the
new version and removes them. Two changes then never edit the same lines.

## Write a fragment

Name the file `+<slug>.<type>.md`:

- `+` marks a fragment without an issue number; the changelog cites none.
- `<slug>` is lower-case letters, digits and hyphens, and says what changed, for example `+studio-restart-lock`.
- `<type>` is the section: `security`, `added`, `changed`, `fixed`, `removed` or `hygiene` (Repository hygiene).

The file starts with the licence header as an HTML comment, like every other fragment here; the release leaves it out.
Copy it from a fragment beside yours and set the present year.

Write the text of one entry below it, without the leading dash and without a heading; the template adds both. Say what changes
for the reader and why. Wrap lines at 120 characters.

`python tools/check_changelog_fragments.py` checks the names, the entries and the start marker in `CHANGELOG.md`. It
runs as a commit hook, and CI also renders the fragments with towncrier.

## Build the section at a release

```bash
python -m pip install --require-hashes -r requirements/towncrier.txt
towncrier build --yes --version 4.4.0
cp CHANGELOG.md docs/CHANGELOG.md
python tools/check_changelog_fragments.py --release 4.4.0
```

`towncrier build --draft --version 4.4.0` prints the section and changes nothing.
