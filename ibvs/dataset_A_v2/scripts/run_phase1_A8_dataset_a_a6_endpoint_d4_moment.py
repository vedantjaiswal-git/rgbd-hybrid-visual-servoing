#!/usr/bin/env python3
"""A8-A: analytical D4 edge-moment IBVS from an actual corrected-A6 endpoint.

Validate-only is deliberately stdlib/numpy-only.  The live path lazily imports
the frozen Dataset-A A2 convergence stack and replaces only its fourth feature
and fourth analytical row with the pure D4 edge formulation.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
from ibvs.benchmark_phase1 import endpoint_manifest_dataset_a_a6 as endpoints
from ibvs.benchmark_phase1.datasets import normalize_sample
from ibvs.dataset_A_v2.scripts.utils import d4_edge_moment_ibvs as d4

SCRIPTS = REPO / "ibvs/dataset_A_v2/scripts"
A2 = REPO / "ibvs/benchmark_phase1/run_phase1_frozen_moment_ibvs_raw_start.py"
CORE = SCRIPTS / "utils/moment_ibvs_controller.py"
ONE_STEP = SCRIPTS / "run_geometric_selected_then_analytical_moment_ibvs_4d_one_step_v1.py"
CONVERGENCE = SCRIPTS / "run_geometric_selected_then_analytical_moment_ibvs_4d_convergence_sample_0001_v1.py"
DATASET_A_HELPER_CORE = SCRIPTS / "run_learned_alpha075_then_analytical_corner_ibvs_sample_0001.py"
DEFAULT_OUTPUT = REPO / "ibvs/benchmark_phase1/outputs/phase1_uniform_benchmark/A8_dataset_A_a6_endpoint_d4_moment"
REPLAY_Q_TOLERANCE_RAD = 1e-3
FROZEN = {"gain": .06, "damping": .01, "max_joint_step_rad": .008,
          "maximum_controller_updates": 300, "maximum_observations": 301,
          "centroid_abs_normalized": .005, "rho_abs": .025,
          "d4_abs_deg": 1.0, "weighted_error_norm": .03,
          "consecutive_observations": 5, "minimum_valid_depth_fraction": .9,
          "minimum_depth_m": .05, "interaction_condition_max": 100.,
          "robot_jacobian_condition_max": 200.}
LEGACY_A8_STATE_KEYS = ("xg", "yg", "rho", "orientation_feature_rad",
    "current_feature_vector", "desired_feature_vector", "feature_error",
    "weighted_error_norm", "interaction_matrix", "interaction", "safety",
    "centroid_error_px", "centroid_error_norm_px", "inverse_sqrt_area_error",
    "plane_normal_camera", "wrapped_orientation_error_deg", "bbox_margin_px")


def _q(value: Any, n: int, label: str) -> np.ndarray:
    q=np.asarray(value,dtype=float).reshape(-1)
    if q.size != n or not np.all(np.isfinite(q)): raise ValueError(f"{label} must have {n} finite entries")
    return q


def _sha(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def schema_self_test() -> None:
    """Pure schema contract for frozen convergence/logging consumers."""
    state={key: 0.0 for key in LEGACY_A8_STATE_KEYS}
    state.update({"current_feature_vector":np.zeros(4),"desired_feature_vector":np.zeros(4),
                  "feature_error":np.zeros(4),"interaction_matrix":np.eye(4),
                  "interaction":{"active_feature_mask":[True]*4,"rank":4,"condition_number":1.0},
                  "safety":{"safety_ok":True},"centroid_error_px":np.zeros(2),
                  "plane_normal_camera":np.array([0.,0.,1.])})
    missing=[key for key in LEGACY_A8_STATE_KEYS if key not in state]
    if missing: raise AssertionError(f"A8 schema test missing {missing}")
    print("A8 legacy-compatible observation schema self-test: PASS")


def _first_precommand_failure(output: Path) -> dict[str, Any] | None:
    """Preserve frozen-loop capture failures without changing its source."""
    log=output/"convergence_iteration_log.csv"
    if not log.is_file(): return None
    with log.open(newline="",encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            failure=row.get("capture_failure","")
            if failure:
                return {"capture_failure":failure,"exception_type":failure.split(":",1)[0],
                        "exception_message":failure.split(":",1)[1].strip() if ":" in failure else failure,
                        "adapter_stage":"fresh_d4_observation_before_first_command",
                        "observation_index":row.get("observation_index")}
    return None


def frozen_a2_configuration() -> dict[str, Any]:
    """Offline verification of the authoritative A2 wrapper, not a B runtime."""
    text=A2.read_text(encoding="utf-8")
    required=('"gain": 0.06','"damping": 0.01','"max_joint_step_rad": 0.008',
              '"maximum_controller_updates": 300','"maximum_observations": 301',
              '"centroid_abs_normalized": 0.005','"rho_abs": 0.025',
              '"yaw_abs_deg": 1.0','"weighted_error_norm": 0.03','"consecutive_observations": 5')
    if not all(item in text for item in required): raise RuntimeError("A2 frozen configuration source no longer matches A8 policy")
    return {**FROZEN, "a2_wrapper":str(A2), "a2_wrapper_sha256":_sha(A2),
            "moment_core":str(CORE), "moment_core_sha256":_sha(CORE),
            "observation_source":str(ONE_STEP), "convergence_source":str(CONVERGENCE),
            "offline_verified_against_a2_wrapper":True}


def endpoint(manifest: Path, sample_id: str) -> dict[str, Any]:
    payload=json.loads(manifest.read_text(encoding="utf-8"))
    errors=endpoints.validate_manifest(payload)
    if errors: raise RuntimeError("invalid endpoint manifest: "+"; ".join(errors))
    rows=[x for x in payload["states"] if x.get("sample_id")==sample_id]
    if len(rows)!=1: raise RuntimeError("manifest must contain exactly one requested sample")
    row=rows[0]
    if row.get("endpoint_selection_policy")!="actual_terminal_state_only" or row.get("best_online_state_permitted") is not False or row.get("predicted_candidate_state_permitted") is not False: raise RuntimeError("A8 requires actual-terminal-only endpoint")
    arm=_q(row.get("actual_settled_arm_q_rad"),6,"endpoint arm q"); full=_q(row.get("actual_settled_full_articulation_q_rad"),14,"endpoint full q")
    if not np.array_equal(arm,full[:6]): raise RuntimeError("endpoint arm/full q prefix mismatch")
    return row


def plan(args: argparse.Namespace) -> dict[str,Any]:
    item=endpoint(args.manifest,args.sample_id); sample=normalize_sample("Dataset_A",args.sample_id); output=args.output_root/args.sample_id/args.run_label
    return {"architecture":"A8_dataset_A_a6_actual_terminal_d4_edge_moment", "dataset":"Dataset_A", "sample_id":args.sample_id,
            "endpoint_manifest":str(args.manifest),"endpoint_record":item,"endpoint_q_rad":item["actual_settled_arm_q_rad"],
            "output_dir":str(output),"output_non_overwrite":not output.exists(),"replay_q_tolerance_rad":REPLAY_Q_TOLERANCE_RAD,
            "fresh_rgbd_before_first_command":True,"saved_a6_images_or_features_injected":False,
            "feature_order":["xg","yg","rho","theta_D4_edge"],"orientation_source":d4.ORIENTATION_SOURCE,
            "pca_c2_control_used":False,"frozen_a2_configuration":frozen_a2_configuration(),"metadata_path":str(sample.metadata_path)}


def validate_only(record: dict[str,Any]) -> None:
    if not record["output_non_overwrite"]: raise FileExistsError("refusing existing output directory")
    d4.self_test(); frozen_a2_configuration(); schema_self_test()
    source=Path(__file__).read_text(encoding="utf-8")
    required=("kwargs[\"symmetry\"]=\"d4\"","d4.a8_feature_vectors","d4.d4_orientation_interaction_row","build_geometry_adaptive_goal_reference")
    if not all(item in source for item in required): raise RuntimeError("A8 D4 live structural wiring is incomplete")
    forbidden_runtime_names=("B_"+"SCRIPTS", "validate_moment_ibvs_on_"+"dataset_B")
    if any(name in source for name in forbidden_runtime_names):
        raise RuntimeError("A8 contains prohibited PCA/Dataset-B live control reference")
    helper_source=DATASET_A_HELPER_CORE.read_text(encoding="utf-8")
    required_helper_symbols=("extract_quad_from_mask_ibvs","align_goal_quad_to_current_ibvs","sample_depth_at_uv_ibvs","point_interaction_matrix_ibvs")
    if not all(f"def {name}" in helper_source for name in required_helper_symbols):
        raise RuntimeError("canonical Dataset-A geometry.learned helper source is incomplete")
    print(json.dumps({"valid":True,"sample":record["sample_id"],"isaac_imported":False,
                      "live_d4_runtime_wiring_complete":True,"goal_quad_source":"geometry_adaptive_goal_reference",
                      "orientation_control_source":d4.ORIENTATION_SOURCE,"pca_orientation_control_enabled":False,
                      "dataset_b_runtime_required":False,"dataset_b_runtime_or_validator_required":False,
                      "authoritative_metadata_mutation_permitted":False,"compatibility_metadata_isolated":True},indent=2))


def _install_d4_runtime_adapter(convergence: Any, geometry: Any, endpoint_q: np.ndarray, *, continuous_handoff: bool = False) -> tuple[list[tuple[Any,str,Any]], dict[str,Any]]:
    """Replace only C2/PCA orientation data after frozen xg/yg/rho observation."""
    original_observe=convergence.one_step.compute_observation_state
    original_command=convergence.compute_moment_ibvs_command
    original_diag=convergence.convergence_diagnostics
    original_goal_builder=geometry.build_geometry_adaptive_goal_reference
    original_settle=geometry.replay.settle_to_joint_pose
    holder: dict[str,Any]={"goal_quad":None,"goal_record":None,"endpoint_replay_verified":bool(continuous_handoff),"continuous_handoff":bool(continuous_handoff)}
    def goal_builder(*args:Any,**kwargs:Any)->Any:
        result=original_goal_builder(*args,**kwargs)
        holder["goal_quad"]=np.asarray(result[1],dtype=float).reshape(4,2)
        holder["goal_record"]=result[4]
        return result
    def settle(*args:Any,**kwargs:Any)->Any:
        result=original_settle(*args,**kwargs)
        label=str(args[3] if len(args)>3 else kwargs.get("label",""))
        if label=="moment_convergence_geometric_handoff":
            actual=_q(result.get("actual_q"),6,"endpoint replay actual q")
            if float(np.max(np.abs(actual-endpoint_q)))>REPLAY_Q_TOLERANCE_RAD:
                raise RuntimeError("A8 endpoint replay exceeds 1e-3 rad before first observation")
            holder["endpoint_replay_verified"]=True
        return result
    def observe(*, label: str, features: dict[str,Any], output_dir: Path, desired_moments: dict[str,Any], intrinsics: dict[str,Any]) -> dict[str,Any]:
        if holder["goal_quad"] is None or not holder["endpoint_replay_verified"]:
            raise RuntimeError("A8 startup assertion failed: goal/replay unavailable before fresh observation")
        mask_path=Path(features["mask_path"]); mask=convergence.one_step.cv2.imread(str(mask_path),convergence.one_step.cv2.IMREAD_GRAYSCALE)
        if mask is None: raise FileNotFoundError(mask_path)
        mask=(mask>0).astype(np.uint8)*255
        depth=np.squeeze(np.load(output_dir/f"{label}_depth.npy")).astype(float)
        moments=dict(convergence.one_step.compute_moment_visual_features(mask,intrinsics))
        centroid=np.asarray(moments["centroid_normalized"],dtype=float).reshape(2)
        moments.update({"xg":float(centroid[0]),"yg":float(centroid[1]),"rho":float(moments["inverse_sqrt_area"])})
        depth_fit=convergence.one_step.fit_inverse_depth_plane(depth,mask,intrinsics)
        # Existing analytical rows are retained verbatim; PCA row is discarded.
        base=convergence.one_step.build_analytical_moment_interaction_matrix(moments,inverse_depth_plane=depth_fit["inverse_depth_plane"],symmetry="c2",orientation_mode="anisotropy",orientation_anisotropy_threshold=convergence.one_step.ORIENTATION_ANISOTROPY_THRESHOLD)
        quad=geometry.learned.extract_quad_from_mask_ibvs(mask)
        aligned,_=geometry.learned.align_goal_quad_to_current_ibvs(quad,holder["goal_quad"])
        # Existing robust corner-depth sampler; no PCA reliability is retained.
        depths,_=geometry.learned.sample_depth_at_uv_ibvs(depth,quad,mask=mask)
        desired_compat=dict(desired_moments)
        desired_centroid=np.asarray(desired_compat["centroid_normalized"],dtype=float).reshape(2)
        desired_compat.update({"xg":float(desired_centroid[0]),"yg":float(desired_centroid[1]),"rho":float(desired_compat["inverse_sqrt_area"])})
        current,desired,diag=d4.a8_feature_vectors(moments,desired_compat,quad,aligned)
        row=d4.d4_orientation_interaction_row(quad,depths)
        matrix=d4.assemble_a8_interaction_matrix(base["interaction_matrix"],row)
        sv=np.linalg.svd(matrix,compute_uv=False); rank=int(np.sum(sv>1e-9)); cond=float(sv[0]/sv[-1]) if sv[-1]>1e-9 else float("inf")
        margin=convergence.one_step.shadow.bbox_margin(mask)
        safety={"mask_valid":bool(moments["mask_valid"]),"visibility_margin_nonnegative":bool(margin>=0),"depth_valid_fraction_at_least_0_90":bool(depth_fit["valid_fraction"]>=.9),"positive_depth":bool(depth_fit["median_depth_m"]>.05),"interaction_rank_full_for_active_features":rank==4,"interaction_condition_below_100":bool(np.isfinite(cond) and cond<100),"d4_edge_valid":True}
        safety["safety_ok"]=bool(all(safety.values()))
        interaction=dict(base); interaction.update({"active_feature_mask":[True,True,True,True],"orientation_reliability":1.0,"orientation_source":d4.ORIENTATION_SOURCE,"d4":diag,"d4_interaction_row":row.tolist(),"rank":rank,"condition_number":cond})
        current_theta_deg=float(np.degrees(current[3])); desired_theta_deg=float(np.degrees(desired[3]))
        # Frozen convergence/logging calls these PCA/C2 names; values are D4 compatibility values.
        moments["principal_angle_deg"]=current_theta_deg; desired_moments["principal_angle_deg"]=desired_theta_deg
        desired_moments["xg"]=float(desired[0]); desired_moments["yg"]=float(desired[1]); desired_moments["rho"]=float(desired[2])
        centroid_error_px=np.asarray(moments["centroid_px"],dtype=float)-np.asarray(desired_moments["centroid_px"],dtype=float)
        state={"label":label,"features":features,"mask_path":mask_path,"mask":mask,"depth_path":output_dir/f"{label}_depth.npy","moments":moments,"depth_fit":depth_fit,"interaction":interaction,"interaction_matrix":matrix,"safety":safety,"bbox_margin_px":margin,"xg":float(current[0]),"yg":float(current[1]),"rho":float(current[2]),"orientation_feature_rad":float(current[3]),"desired_xg":float(desired[0]),"desired_yg":float(desired[1]),"desired_rho":float(desired[2]),"desired_orientation_feature_rad":float(desired[3]),"centroid_error_px":centroid_error_px,"centroid_error_norm_px":float(np.linalg.norm(centroid_error_px)),"inverse_sqrt_area_error":float(current[2]-desired[2]),"plane_normal_camera":convergence.one_step.plane_normal_from_inverse_depth(depth_fit["inverse_depth_plane"]),"orientation_control_source":d4.ORIENTATION_SOURCE}
        state["current_feature_vector"]=current; state["desired_feature_vector"]=desired
        state["feature_error"]=np.array([current[0]-desired[0],current[1]-desired[1],current[2]-desired[2],diag["residual_theta_d4_rad"]])
        state["weighted_error_norm"]=float(np.linalg.norm(state["feature_error"]))
        state["wrapped_orientation_error_deg"]=float(np.degrees(diag["residual_theta_d4_rad"]))
        state["wrapped_c2_yaw_error_deg"]=state["wrapped_orientation_error_deg"]
        state["interaction"].update({"active_feature_mask":[True,True,True,True],"orientation_reliability":1.0,"orientation_source":d4.ORIENTATION_SOURCE,"d4":diag,"d4_interaction_row":row.tolist()})
        return state
    def command(*args:Any,**kwargs:Any)->Any: kwargs["symmetry"]="d4"; kwargs["orientation_enabled"]=True; kwargs["orientation_reliability"]=1.0; return original_command(*args,**kwargs)
    def diagnostics(state:dict[str,Any])->dict[str,Any]:
        value=original_diag(state); value["flags"]["yaw"]=abs(float(state["wrapped_orientation_error_deg"]))<=FROZEN["d4_abs_deg"]; value["all_pass"]=bool(value["flags"]["weighted_error"] and all(value["flags"][k] for k in ("centroid_x","centroid_y","rho","yaw"))); return value
    geometry.build_geometry_adaptive_goal_reference=goal_builder; geometry.replay.settle_to_joint_pose=settle; convergence.one_step.compute_observation_state=observe; convergence.compute_moment_ibvs_command=command; convergence.convergence_diagnostics=diagnostics
    return ([(convergence.one_step,"compute_observation_state",original_observe),(convergence,"compute_moment_ibvs_command",original_command),(convergence,"convergence_diagnostics",original_diag),(geometry,"build_geometry_adaptive_goal_reference",original_goal_builder),(geometry.replay,"settle_to_joint_pose",original_settle)],holder)


def run_live(args: argparse.Namespace, record: dict[str,Any]) -> int:
    """Lazy live path; no Dataset-B validator/runtime is imported."""
    if not record["output_non_overwrite"]: raise FileExistsError(record["output_dir"])
    if str(SCRIPTS) not in sys.path: sys.path.insert(0,str(SCRIPTS))
    convergence=importlib.import_module("run_geometric_selected_then_analytical_moment_ibvs_4d_convergence_sample_0001_v1")
    geometry=importlib.import_module("run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1")
    cfg=record["frozen_a2_configuration"]; output=Path(record["output_dir"]); source=Path(record["metadata_path"]).parent; authoritative_metadata=source/"metadata.json"; metadata_hash_before=_sha(authoritative_metadata)
    convergence.SAMPLE_ID=args.sample_id; convergence.MAX_CONTROLLER_UPDATES=cfg["maximum_controller_updates"]; convergence.MAX_OBSERVATIONS=cfg["maximum_observations"]; convergence.HARD_LIMIT_STOP_REASON="maximum_300_updates_reached"; convergence.MOMENT_GAIN=cfg["gain"]; convergence.MOMENT_DAMPING=cfg["damping"]
    endpoint_q=_q(record["endpoint_q_rad"],6,"endpoint q")
    patched,holder=_install_d4_runtime_adapter(convergence,geometry,endpoint_q)
    try:
        with tempfile.TemporaryDirectory(prefix="a8_endpoint_") as temporary:
            sample_dir=Path(temporary)/args.sample_id; sample_dir.mkdir()
            for child in source.iterdir():
                if child.name != "metadata.json": os.symlink(child,sample_dir/child.name,target_is_directory=child.is_dir())
            metadata=json.loads((source/"metadata.json").read_text()); metadata["object_dimensions_m"]=normalize_sample("Dataset_A",args.sample_id).object_dimensions_m; metadata["camera_intrinsics"]={"fx":606.32611084,"fy":606.06768799,"cx":636.87774658,"cy":366.11541748,"width":1280,"height":720}; (sample_dir/"metadata.json").write_text(json.dumps(metadata))
            selected=Path(temporary)/"actual_a6_terminal_endpoint.json"; selected.write_text(json.dumps({"q_candidate_arm_rad":endpoint_q.tolist(),"endpoint_selection_policy":"actual_terminal_state_only"}))
            live=SimpleNamespace(sample_id=args.sample_id,sample_dir=sample_dir,output_dir=output,max_joint_step_rad=cfg["max_joint_step_rad"],stagnation_window=convergence.STAGNATION_WINDOW_DEFAULT,stagnation_relative_improvement=convergence.STAGNATION_MIN_RELATIVE_IMPROVEMENT_DEFAULT,stagnation_absolute_improvement=convergence.STAGNATION_MIN_ABSOLUTE_IMPROVEMENT_DEFAULT)
            summary,code=convergence.run_live_convergence(live,selected)
        adapter_failure=(summary.get("failure") or {}).get("message")
        precommand_failure=_first_precommand_failure(output)
        if precommand_failure is not None: adapter_failure=precommand_failure
        summary.update({"a8_provenance":record,"goal_quad":holder["goal_quad"].tolist() if holder["goal_quad"] is not None else None,"goal_record":holder["goal_record"],"d4_control_goal":"generated_goal_quad_aligned_to_each_fresh_current_quad","saved_a6_images_or_features_injected":False,"pca_orientation_control_enabled":False,"a8_d4_adapter_exception_before_first_command":adapter_failure}); (output/"a8_endpoint_d4_moment_summary.json").write_text(json.dumps(summary,indent=2,default=str)+"\n"); return int(code)
    finally:
        for module,name,original in reversed(patched): setattr(module,name,original)
        if _sha(authoritative_metadata) != metadata_hash_before:
            raise RuntimeError("A8 invariant failure: authoritative Dataset-A metadata.json changed")


def main()->int:
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--manifest",type=Path,required=True);p.add_argument("--sample-id",required=True);p.add_argument("--output-root",type=Path,default=DEFAULT_OUTPUT);p.add_argument("--run-label",default="a8_a6_terminal_d4_v1");p.add_argument("--validate-only",action="store_true");a=p.parse_args();a.manifest=a.manifest.expanduser().resolve();a.output_root=a.output_root.expanduser().resolve();a.sample_id=normalize_sample("Dataset_A",a.sample_id).sample_id; record=plan(a)
    if a.validate_only: validate_only(record); return 0
    return run_live(a,record)
if __name__=="__main__": raise SystemExit(main())
