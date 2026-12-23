# Publication scope and licensing

The research source is publicly published at
[vedantjaiswal-git/rgbd-hybrid-visual-servoing](https://github.com/vedantjaiswal-git/rgbd-hybrid-visual-servoing).
Initial GitHub publication was verified on 22 December 2026 at baseline
`10f6db94109a92605e27a6ac15da0d17815bf464`. The 220-file cleanup was merged
into `main` on 23 December 2026 at
`dd4ee038255ae74783a7f98fd11da59c9290d337`. The software and curated research
portfolio were published as [**v1.0.0 on 23 December 2026**](https://github.com/vedantjaiswal-git/rgbd-hybrid-visual-servoing/releases/tag/v1.0.0).
The annotated `v1.0.0` tag points to the original release commit
`ed14371babdf2206b0d4074a85a581e4192a7c49`; subsequent documentation corrections
do not move that tag.

| Publication item | Current status |
| --- | --- |
| GitHub source repository | Public publication completed |
| RST/institutional publication | Pending; no institutional release or endorsement claimed |
| GitHub software / research-portfolio release | Published v1.0.0, 23 December 2026; annotated tag and GitHub Release available |
| DOI | No DOI recorded; registration remains a separate future step |
| Historical installed Robotiq identity | Unresolved provenance limitation; not claimed to match upstream |

Earlier local-preparation statements in dated history describe their original
stage and do not imply that today's repository remains unpublished.

## Decisions recorded on 22 December 2026

The author selected **MIT for authored software** and **CC BY 4.0 for authored
documentation, figures and data**. The grants are in [LICENSE](../LICENSE) and
[LICENSE-CONTENT.md](../LICENSE-CONTENT.md). Original methodological work,
simulation/UR10 implementation, measurements and authored figures remain included.
Working at an institute is not evidence that all such research is restricted.
No specific embargo or agreement restricting the author's research was identified
in the materials inspected; this is not a legal opinion on undisclosed agreements.

| Material | Release treatment | Outstanding issue |
| --- | --- | --- |
| Authored research software | Included; MIT | Third-party portions retain their own terms |
| Original documentation, plots, measurements, RGB-D samples and robot photographs | Included; CC BY 4.0 | No blanket institutional approval requirement inferred |
| Robotiq RTU register/layout adaptation | Retain current project adapter; attributed BSD-3-Clause material and MIT additions distinguished | Exact historical installation remains unverified; scoped decision below |
| Images depicting simulation assets | Rendered research outputs retained with thesis/vendor attribution; no raw assets distributed | No specific restriction identified; underlying vendor assets are not relicensed |
| Robot descriptions, meshes, vendor scenes and installed platform packages | External runtime dependencies, not bundled | Permission/licence would be needed for any later redistribution; not a blocker for the current authored source |
| Complete thesis/deck, private history and administrative records | Outside this portfolio's distribution scope | None for this repository; cite thesis instead |

## Robotiq publication decision

**Retain the present adapter and research implementation with the qualified
attribution in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).** No source
removal or additional redistribution restriction on the current implementation
is justified by the evidence inspected. This is an evidence-based release
assessment, not certification of ownership of every line or advice about
undisclosed contracts.

The relevant distinction is between the code being distributed and the exact
historical installation. The current adapter acknowledges protocol-layout reuse;
its command/status mappings agree with the inspected public Robotiq source, whose
BSD copyright, conditions and disclaimer are retained. The public modules' ROS
classes/PyModbus implementation and the installed RST driver package are not
bundled. Project-specific transport, supervision and grasp integration differ
from the inspected upstream implementations. The reset/activation behaviour is
separately credited to the RST installation record.

Missing installed bytes prevent an exact-version comparison and leave local
modifications unknown. That does **not**, by itself, establish that the current
project adapter contains unlicensed local expression. Conversely, a public BSD
notice is not proof of the installed source's identity. The distinction between
functional interfaces and protected source expression is also recognised in
[Directive 2009/24/EC, Article 1(2)](https://eur-lex.europa.eu/eli/dir/2009/24/oj/eng)
and the Court's [SAS Institute judgment summary](https://curia.europa.eu/site/upload/docs/application/pdf/2012-05/cp120053en.pdf).
This review does not assert a clean-room history or rely on those rules to grant
permission for unidentified copied code.

**Publication recommendation:** the current repository may proceed after review
of these documentation corrections, preserving both applicable notices and the
explicit installation qualification. Exact installed-source recovery remains a
historical reproducibility task, rather than an automatic release prerequisite
for this bounded distribution. Reopen the affected-code review if evidence of
copied local-only expression or a specific conflicting agreement appears. Do not
redistribute the unverified installed package under this assessment.

## Other included material

The simulator images are rendered research outputs rather than redistributed
USD/mesh/runtime packages. NVIDIA's [licensing FAQ](https://docs.isaacsim.omniverse.nvidia.com/latest/common/license-faq.html)
distinguishes simulation outputs from runtime redistribution; on that basis no
blanket screenshot exclusion is imposed. The author's CC licence does not grant
rights in underlying vendor assets or trademarks. No specific conflicting asset
term was identified in this review. B1 observations are physical camera frames.
The machine-readable decision register is
[publication_approvals.csv](../provenance/publication_approvals.csv).

## Sensitive-information review

Private home paths and network endpoints were replaced by environment/configuration
contracts during candidate preparation. No credentials, private keys, private Git
history or original home-pose file are intended for this distribution. Retained
joint/geometry/calibration research values are not removed merely for being
laboratory measurements. The validator checks scoped credential/path patterns,
local links, source identities, frozen sources and text formats. It does not claim
an exhaustive secret or legal-rights certification.

## Local changes and further publication

Run `python scripts/validate_release.py` for technical checks. Add `--publication`
to enforce only unresolved decisions affecting included material (exit 2 means
those decisions remain open; exit 1 means a technical failure).

Keep the qualified Robotiq attribution and full notices with the distributed
source. The decision register records the scope of the release assessment; it
does not assert an independently verified historical installation or external
rights-holder approval. An excluded dependency is not an included-file
publication blocker. New rights evidence calls for review of the affected
material, rather than exclusion of unrelated contributions.

GitHub is the existing public source destination, with the v1.0.0 annotated tag and GitHub Release published. Further pushes require review and explicit approval. An eventual RST mirror should identify the same reviewed commit/tag; it is a separate institutional publication step. DOI registration remains a separate future step and has not yet been completed. The [cleanup review](cleanup_review.md) records the historical pre-merge scope and validation.

## Distribution boundary

The portfolio retains the authored scientific implementation, comparative
simulation studies, physical UR10 research, results and representative evidence.
The following are distribution choices or specific external dependencies.

| Material not bundled | Reason and retained alternative |
| --- | --- |
| Original Git history, bundles and reflogs | Independent public history; source revision and hashes retained |
| Robot URDF/Xacro/meshes, vendor scenes, installed drivers/controllers/launch packages | External platform assets with separate terms; authored adapters, configuration contracts and source map retained |
| Complete thesis/deck and administrative records | Portfolio scope and personal/template content; thesis citation, research figures and quantitative results retained |
| Credentials, private endpoints and personal home paths | Replaced by local configuration/environment contracts |
| Complete raw archives, repeated development runs and caches | Curated endpoint populations, representative measured RGB-D and original panels provide a compact portfolio |
| Learning development tree | Outside the final analytical method; reused analytical helpers retained |
| Isolated Jacobian17 development experiment | Recoverable at the unchanged pre-cleanup main baseline; outside the final method |
| Original phone recordings/audio | Not required for this compact distribution; original thesis image sequences retained |

No blanket exclusion is made because a file originated at RST. Omitted platform
assets are not declared proprietary merely by their origin; their specific
redistribution terms would need to be established before bundling them. See
[publication scope](publication.md).

## v1.0.0 distribution

This version packages the completed thesis software, engineering documentation,
curated measurements and approved figures/media. Its validation reproduces
existing endpoint statistics and checks source/evidence integrity; it does not
add experiments or demonstrate a new physical success rate. GitHub's automatically
generated source archives contain only the reviewed repository tree. No private
thesis archive, restricted institutional material or unapproved raw research data
is added as a release asset.

The v1.0.0 software and research-portfolio release is publicly available on GitHub. Institutional RST research-data publication and DOI registration remain separate pending milestones. No institutional release or DOI is claimed. The qualified Robotiq source-provenance limitation and all existing distribution boundaries continue to apply.
