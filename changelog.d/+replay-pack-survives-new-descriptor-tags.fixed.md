<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio replay pack still runs after a release that changes only the tags, texts or
evidence of its model. The new behaviour tags of 39 models would have made their older
packs count as packs of another model. Such a change is reported as drift now, with both
descriptor digests, and refused unless `--allow-runtime-drift` admits it. The same holds
for packs of 4.3.0 of 25 models whose file changed only in how it looks for Julia. Another
change of the equations, parameters, state, code or schema of a model is refused as before.
