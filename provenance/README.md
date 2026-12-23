# Research provenance

[source_inventory.csv](source_inventory.csv) maps imported files to archive-relative
sources and original/current SHA-256 identities. Transformations describe
portability, sanitisation and table curation; original hashes are never replaced
by derivative hashes. The frozen-source manifest verifies the 30 portable
algorithm dependencies. A Windows path-separator correction in the loader is
recorded separately from those numerical algorithms.

[research_sources.json](research_sources.json) identifies the submitted thesis,
defence and authoritative source revision. Their binaries and private Git history
are not copied into this portfolio. The thesis/deck guide the scientific narrative;
historical development notes do not override their final results.

[publication_approvals.csv](publication_approvals.csv) records the author's MIT /
CC BY decision and the scoped Robotiq retention assessment. Exact historical
installed-source identity remains unverified; it is not represented as a verified
upstream match or an automatic restriction on the current adapter. The register
does not infer restrictions merely from institutional origin. Validator outputs and local
execution logs go to ignored `build/`; they are not part of the public narrative.

## Public repository status

The source is [public on GitHub](https://github.com/vedantjaiswal-git/rgbd-hybrid-visual-servoing).
The existing private-source identities and transformations above remain historical
provenance; they are not assertions that GitHub publication is still pending.
RST/institutional publication remains pending, and no DOI is recorded. The exact
historical installed Robotiq source remains unverified despite public source
publication. See [publication scope](../docs/publication.md).

## Cleanup baseline

[cleanup_disposition.csv](cleanup_disposition.csv) records one decision for each
of the 254 files at main commit `8c9ed42e96e9c299abf700d5752ef460441bea18`, including
content, dependencies, references, evidence status and original public SHA-256.
Removed development files are recoverable from that commit. No private archive
is edited. Source paths/imports were relocated mechanically; the review verifies
AST changes against that limited transformation, and preserves original archive
hashes separately from current candidate hashes.
