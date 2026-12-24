# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The names a person types to run this package, as they appear in every message it prints.

There is no console script any more (the app is the only way in), so the module form is the
only form that exists. Keeping it here means a rename touches one line, and a guard test
fails if a message names the bare command again.
"""

PROG = "python -m senbonzakura"
CHECK_PROG = "python -m senbonzakura check"

#: Where a person who installed the package finds the guide. `docs/` is in the repository and in no
#: wheel, so output that names a page by its repository path sends an installed user looking for a
#: file they do not have. Pinned to `main` rather than `dev`: a reader following a link out of a
#: released build should land on the released prose, not on whatever is in flight.
DOCS = "https://github.com/senbonai/senbonzakura/blob/main/docs"

#: Where a person with a defective install is asked to report it.
ISSUES = "https://github.com/senbonai/senbonzakura/issues"


def doc_url(page):
    """A followable link to one guide page, given its name without the extension.

    Takes the name rather than the path so a caller cannot half-write the URL, and so the one place
    that knows the layout is this one. `doc_url("guide/what-we-know")` is the shape.
    """
    return f"{DOCS}/{str(page).strip('/')}.md"
