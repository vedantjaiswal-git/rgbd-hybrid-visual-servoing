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
CC BY decision and the specific installed-source provenance check still open. It does not
infer restrictions merely from institutional origin. Validator outputs and local
execution logs go to ignored `build/`; they are not part of the public narrative.
