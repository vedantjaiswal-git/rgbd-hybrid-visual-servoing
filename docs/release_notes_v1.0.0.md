# v1.0.0 — Master's thesis research snapshot (draft)

**Proposed version, not an issued release or tag.** A stable scientific snapshot,
not a production robot application or a guaranteed stable control API. Package
and citation versions remain `0.1.0rc1` / `0.1.0-rc.1` until release approval.

## Research scope and contributions

Implementation and evaluation for Vedant Vinod Jaiswal's TU Dortmund Master's
thesis, *An RGB-D-Based Hybrid Visual Servoing Framework for Object Grasping with
an Eye-in-Hand Robot* (2026). Eye-in-hand RGB-D perception, symmetry-aware
features and analytical goals support receding geometric positioning and
conditional moment-based IBVS, in Isaac simulation and on a physical UR10.
Accepted positioning precedes a separate descent, closure and lift extension.

## Experimental evidence

- A1–A8 simulation comparison: 794 retained endpoints, explicit denominators and
  A8 mean centroid errors of 3.50 px cube / 4.65 px rectangular cuboid. Different
  protocols preclude an equal-budget causal interpretation.
- Frozen same-class study: 100 configurations over eight known geometries;
  93 numerical acceptances and 97 separately assessed operational alignments.
- Nine selected successful physical UR10 executions across three geometries:
  mean terminal errors of 3.84 px centroid, 4.07% area and 0.73° orientation.
  These demonstrate feasibility, not an unbiased physical success probability.
- Original figures, photographs, measured RGB-D samples and source/data provenance.

## Reproducibility

Portable tests, standard-library table reproduction and release validation are
included. CI is configured for Python 3.10 / 3.12 on Linux, with NumPy and headless
OpenCV. Hosted CI must be checked after an approved push; configuration alone
does not establish a passing run. The historical preparation baseline was
29 passed / one OpenCV-dependent test skipped. New actual local results are
reported separately in the final review. No new simulation or hardware campaign
forms part of this presentation update.

## Known limitations

Known cuboid geometry, stationary targets and adequate perception/depth support
are assumed. Mounting calibration is empirical; analytical admission does not
ensure convergence. Contact motion is not continuously visually controlled.
Full raw campaigns, installed platform packages and model/scene assets are not
bundled. Exact historical installed Robotiq identity remains unverified.
[Limitations](limitations_and_future_work.md) · [Reproduction](reproduction_guide.md).

## Licensing and attribution

Authored software uses [MIT](../LICENSE); authored research content uses
[CC BY 4.0](../LICENSE-CONTENT.md). Robotiq-derived material retains BSD-3-Clause
attribution and the [installation qualification](../THIRD_PARTY_NOTICES.md).
No rights are granted to the unavailable installed RST package or excluded assets.

## Before issuing the versioned release

After review, align `pyproject.toml` and `CITATION.cff` to `1.0.0`, verify the
approved commit and hosted CI, and only then create the `v1.0.0` tag/release with
separate authorisation. GitHub source publication is complete; institutional/RST
publication and DOI registration are separate pending steps. No tag or release
has been created by this preparation.
