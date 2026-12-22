# Publication scope and licensing

This repository is prepared locally for a research portfolio. GitHub/RST creation,
pushes and publication have not been performed.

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
| Authored research software | Included; MIT | None identified beyond the specific adaptation below |
| Original documentation, plots, measurements, RGB-D samples and robot photographs | Included; CC BY 4.0 | No blanket institutional approval requirement inferred |
| Robotiq RTU register/layout adaptation | Included, credited; known upstream BSD notice supplied | Confirm the exact installed `baseCModel` source/notice and any local modifications |
| Images depicting simulation assets | Rendered research outputs retained with thesis/vendor attribution; no raw assets distributed | No specific restriction identified; underlying vendor assets are not relicensed |
| Robot descriptions, meshes, vendor scenes and installed platform packages | External runtime dependencies, not bundled | Permission/licence would be needed for any later redistribution; not a blocker for the current authored source |
| Complete thesis/deck, private history and administrative records | Outside this portfolio's distribution scope | None for this repository; cite thesis instead |

The Robotiq installed-source match is the **specific outstanding check before
publishing the complete bundle**, not a reason to remove the scientific work now.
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

## Local release and eventual publication

Run `python scripts/validate_release.py` for technical checks. Add `--publication`
to enforce only unresolved decisions affecting included material (exit 2 means
those decisions remain open; exit 1 means a technical failure).

Resolve the installed-source check and record its evidence in the register before
publishing the full bundle. An excluded dependency is not an included-file
publication blocker. If new rights evidence appears, review the affected material
rather than excluding unrelated contributions.

After separate publication authorisation, choose the actual canonical GitHub or
RST destination and mirror the same reviewed commit/tag. Add real URLs to README
and CITATION only when they exist. No public namespace or DOI is fabricated.
