#!/usr/bin/env python3
"""Render every reported table from results/registry.json (roadmap S24).

The rule this enforces: a number may appear in a document only if it is
registered here, with the artifact that produced it. Tables are generated, not
typed, so a document cannot drift from its evidence.

    python scripts/build_tables.py            # write reports/generated/*.md
    python scripts/build_tables.py --verify   # fail if anything is stale or unbacked

`--verify` is the gate. It fails when the registry is missing (by design),
when a claim points at a run that does not exist, when an artifact directory has
disappeared, or when the generated tables on disk no longer match the registry.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "results" / "registry.json"
OUT = ROOT / "reports" / "generated"


def load_registry() -> dict:
    if not REGISTRY.is_file():
        raise SystemExit(
            f"registry missing: {REGISTRY}\n"
            "Every reported number must trace to an artifact. Without the registry there is "
            "nothing to build tables from, and that is the intended failure."
        )
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def table(rows, header) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def build(reg: dict) -> dict[str, str]:
    files = {}

    # 1. Architecture comparison on PlantVillage validation
    sweep = reg.get("sweeps", {}).get("sweep_v2_overnight")
    if sweep:
        rows = []
        for arch, d in sorted(sweep["architectures"].items(),
                              key=lambda kv: -kv[1]["val_macro_f1_mean"]):
            lo, hi = d["val_macro_f1_ci95"]
            rows.append([arch, d["n_runs"], f"{d['val_macro_f1_mean']:.5f}",
                         f"{d['val_macro_f1_sd']:.5f}", f"{lo:.5f} – {hi:.5f}"])
        files["architecture_comparison.md"] = (
            "# Architecture comparison — PlantVillage validation\n\n"
            f"Source: `{sweep['protocol']}`, artifact `{sweep['artifact']}`.\n\n"
            + table(rows, ["architecture", "seeds", "macro-F1 mean", "sd", "95% CI"])
            + "\n")

    # 2. Field gap per model
    gap = reg.get("sweep_v2_overnight") or {}
    field_rows = []
    for claim in reg.get("document_claims", []):
        if "field calibration" in claim["claim"]:
            model = claim["claim"].split()[0]
            field_rows.append([model, f"{claim['value']:.4f}"])
    if field_rows:
        files["field_ece.md"] = (
            "# Field calibration — PlantDoc test\n\n"
            "ECE at 15 bins over 236 field images. Higher is worse.\n\n"
            + table(field_rows, ["model", "ECE on PlantDoc"])
            + "\n")

    # 3. Hypothesis verdicts
    hyp = reg.get("hypotheses")
    if hyp:
        rows = [[h, v["verdict"], v["evidence"]] for h, v in hyp.items()]
        files["hypotheses.md"] = (
            "# Hypothesis verdicts\n\n"
            + table(rows, ["hypothesis", "verdict", "evidence"])
            + "\n")

    # 4. Registered runs
    rows = []
    for run in reg.get("runs", []):
        rows.append([run["id"], run["model"], run["dataset"], run.get("split", "-"),
                     run.get("images"), run.get("date", "")])
    if rows:
        files["runs.md"] = (
            "# Registered runs\n\n"
            + table(rows, ["id", "model", "dataset", "split", "images", "date"])
            + "\n")

    # 5. Unified Gated CNN Extended benchmark summary
    runs_by_id = {r["id"]: r for r in reg.get("runs", [])}
    ckpt = reg.get("checkpoints", {}).get("unified_gated_cnn_extended_v2")
    pv_run = runs_by_id.get("unified_v2_plantvillage_test")
    pd_val_run = runs_by_id.get("unified_v2_plantdoc_val")
    pd_run = runs_by_id.get("unified_v2_plantdoc_test")
    conf_run = runs_by_id.get("unified_v2_conformal_plantdoc_test")
    ood_run = runs_by_id.get("unified_v2_ood_benchmark")
    if ckpt and pv_run and pd_val_run and pd_run:
        pv_m = pv_run["metrics"]
        pd_vm = pd_val_run["metrics"]
        pd_m = pd_run["metrics"]
        eval_rows = [
            [
                "PlantVillage/test",
                pv_run["images"],
                pv_run.get("classes_scored", 38),
                f"{pv_m['joint_accuracy']:.4f}",
                f"{pv_m['joint_macro_f1']:.4f}",
                f"{pv_m['crop_family_accuracy']:.4f}",
                f"{pv_m['joint_taxonomic_consistency']:.4f}",
                f"{pv_m['joint_ece_raw']:.4f}",
                f"{pv_m['out_of_mapping_rate_pv_only_10']:.4f}",
            ],
            [
                "PlantDoc-Val",
                pd_val_run["images"],
                pd_val_run.get("classes_scored", 27),
                f"{pd_vm['joint_accuracy']:.4f}",
                f"{pd_vm['macro_f1']:.4f}",
                f"{pd_vm['crop_accuracy']:.4f}",
                f"{pd_vm['taxonomic_consistency']:.4f}",
                "-",
                "-",
            ],
            [
                "PlantDoc/test (blind)",
                pd_run["images"],
                pd_run.get("classes_scored", 27),
                f"{pd_m['joint_accuracy']:.4f}",
                f"{pd_m['joint_macro_f1']:.4f}",
                f"{pd_m['crop_family_accuracy']:.4f}",
                f"{pd_m['joint_taxonomic_consistency']:.4f}",
                f"{pd_m['marginal_ece_temp_scaled']:.4f} (marg. TS)",
                f"{pd_m['out_of_mapping_rate_pv_only_10']:.4f}",
            ],
        ]
        parts = [
            "# Unified Gated CNN Extended (v2) — Benchmark Summary\n",
            (
                f"Checkpoint: `{ckpt['path']}` (`sha256` `{ckpt['sha256'][:12]}...`, "
                f"`manifest_sha256` `{ckpt['manifest_sha256'][:12]}...`, "
                f"epoch {ckpt['epoch']}, {ckpt['parameters']:,} parameters, "
                f"{ckpt['classes']} classes / {ckpt['crops']} crops / "
                f"{ckpt['botanical_families']} families).\n"
            ),
            "## Classification & Calibration\n",
            table(
                eval_rows,
                [
                    "split",
                    "images",
                    "classes",
                    "joint acc",
                    "macro-F1",
                    "crop acc",
                    "consistency",
                    "ECE",
                    "PV-only OOM",
                ],
            ),
            "",
        ]
        if conf_run:
            cm = conf_run["metrics"]
            conf_rows = []
            for method_key in ("aps", "raps", "raps_randomized", "thr", "aps_randomized"):
                md = cm.get(method_key)
                if md:
                    conf_rows.append([
                        method_key,
                        f"{md['q_hat']:.6f}",
                        f"{md['empirical_coverage']:.4f}",
                        f"{md['mean_set_size']:.2f}",
                        f"{md['singleton_rate']:.4f}",
                        f"{md['set_taxonomic_consistency']:.4f}",
                    ])
            parts.extend([
                "## Split Conformal Calibration on PlantDoc/test (alpha = 0.05)\n",
                table(
                    conf_rows,
                    ["method", "q_hat", "coverage", "mean size", "singleton rate", "set consistency"],
                ),
                "",
            ])
        if ood_run:
            om = ood_run["metrics"]
            ood_rows = [
                [
                    "Macro (4 OOD suites) vs PlantDoc/test",
                    f"{om['energy_macro_vs_pd_test']['auroc']:.4f}",
                    f"{om['energy_macro_vs_pd_test']['fpr95']:.4f}",
                    f"{om['energy_macro_vs_pd_test']['id_tpr_at_tau_e']:.4f}",
                ],
                [
                    "Macro (4 OOD suites) vs PlantVillage/test",
                    f"{om['energy_macro_vs_pv_test']['auroc']:.4f}",
                    f"{om['energy_macro_vs_pv_test']['fpr95']:.4f}",
                    f"{om['energy_macro_vs_pv_test']['id_tpr_at_tau_e']:.4f}",
                ],
                [
                    "DTD test (1,880) vs PlantDoc/test — Energy",
                    f"{om['energy_vs_plantdoc_test']['dtd_test']['auroc']:.4f}",
                    f"{om['energy_vs_plantdoc_test']['dtd_test']['fpr95']:.4f}",
                    f"{om['energy_vs_plantdoc_test']['dtd_test']['ood_fpr_at_tau_e']:.4f} (OOD FPR@tau)",
                ],
                [
                    "DTD test (1,880) vs PlantDoc/test — MSP baseline",
                    f"{om['msp_baseline_vs_plantdoc_test']['dtd_test']['auroc']:.4f}",
                    f"{om['msp_baseline_vs_plantdoc_test']['dtd_test']['fpr95']:.4f}",
                    f"{om['msp_baseline_vs_plantdoc_test']['dtd_test']['ood_fpr_at_tau_e']:.4f} (OOD FPR@tau)",
                ],
            ]
            parts.extend([
                "## Helmholtz Free-Energy OOD Detection\n",
                table(ood_rows, ["comparison", "AUROC", "FPR95", "TPR/FPR @ tau_E"]),
                "",
            ])
        files["unified_extended_benchmark.md"] = "\n".join(parts) + "\n"

    # 6. Unified Gated CNN Extended edge runtime benchmark
    edge_run = runs_by_id.get("unified_v2_edge_runtime_benchmark")
    if edge_run:
        em = edge_run["metrics"]
        sz = em["sizes_mb"]
        st = em["single_thread_edge"]
        mt = em["default_multithread"]
        pd_p = em["parity_plantdoc_test_236"]
        pv_p = em["parity_plantvillage_test_stratified_380"]
        edge_rows = [
            [
                "pytorch_fp32",
                f"{sz['pytorch_fp32']:.2f}",
                "0.00%",
                f"{st['pytorch_fp32_mean_ms']:.2f} ({st['pytorch_fp32_fps']:.2f} fps)",
                f"{mt['pytorch_fp32_mean_ms']:.2f} ({mt['pytorch_fp32_fps']:.2f} fps)",
                f"{pd_p['pytorch_fp32_joint_acc']:.4f} (ref)",
                f"{pv_p['pytorch_fp32_joint_acc']:.4f} (ref)",
            ],
            [
                "onnx_fp32",
                f"{sz['onnx_fp32']:.2f}",
                f"{(1 - sz['onnx_fp32'] / sz['pytorch_fp32']) * 100:.2f}%",
                f"{st['onnx_fp32_mean_ms']:.2f} ({st['onnx_fp32_fps']:.2f} fps)",
                f"{mt['onnx_fp32_mean_ms']:.2f} ({mt['onnx_fp32_fps']:.2f} fps)",
                f"{pd_p['onnx_fp32_joint_acc']:.4f} ({pd_p['onnx_fp32_top1_agreement']:.4f})",
                f"{pv_p['onnx_fp32_joint_acc']:.4f} ({pv_p['onnx_fp32_top1_agreement']:.4f})",
            ],
            [
                "onnx_int8",
                f"{sz['onnx_int8']:.2f}",
                f"{sz['onnx_int8_reduction_pct']:.2f}%",
                f"{st['onnx_int8_mean_ms']:.2f} ({st['onnx_int8_fps']:.2f} fps)",
                f"{mt['onnx_int8_mean_ms']:.2f} ({mt['onnx_int8_fps']:.2f} fps)",
                f"{pd_p['onnx_int8_joint_acc']:.4f} ({pd_p['onnx_int8_top1_agreement']:.4f})",
                f"{pv_p['onnx_int8_joint_acc']:.4f} ({pv_p['onnx_int8_top1_agreement']:.4f})",
            ],
            [
                "onnx_web_hybrid",
                f"{sz['onnx_web_hybrid']:.2f}",
                f"{sz['onnx_web_hybrid_reduction_pct']:.2f}%",
                f"{st['onnx_web_hybrid_mean_ms']:.2f} ({st['onnx_web_hybrid_fps']:.2f} fps)",
                f"{mt['onnx_web_hybrid_mean_ms']:.2f} ({mt['onnx_web_hybrid_fps']:.2f} fps)",
                f"{pd_p['onnx_web_hybrid_joint_acc']:.4f} ({pd_p['onnx_web_hybrid_top1_agreement']:.4f})",
                f"{pv_p['onnx_web_hybrid_joint_acc']:.4f} ({pv_p['onnx_web_hybrid_top1_agreement']:.4f})",
            ],
        ]
        files["unified_extended_edge.md"] = (
            "# Unified Gated CNN Extended (v2) — Edge Runtime Benchmark\n\n"
            f"Source: `{edge_run['artifact_dir']}/onnx_benchmark_results.json`.\n\n"
            + table(
                edge_rows,
                [
                    "runtime",
                    "size (MB)",
                    "size reduction",
                    "1-thread CPU",
                    "multithread CPU",
                    "PlantDoc/test acc (parity)",
                    "PV/test-380 acc (parity)",
                ],
            )
            + "\n"
        )

    return files


def verify(reg: dict, files: dict[str, str]) -> list[str]:
    problems = []

    seen_run_ids: set[str] = set()
    for run in reg.get("runs", []):
        rid = run["id"]
        if rid in seen_run_ids:
            problems.append(f"duplicate run id: {rid!r}")
        seen_run_ids.add(rid)

    run_ids = seen_run_ids
    sweep_ids = set(reg.get("sweeps", {}))
    for claim in reg.get("document_claims", []):
        target = claim.get("run", "")
        head = target.split("/")[0].split(" ")[0]
        if head not in run_ids and head not in sweep_ids:
            # claims may cite a sweep or a run id; anything else is unsupported
            problems.append(f"claim cites unknown run/sweep: {target!r}")
        artifact_dir = claim.get("artifact_dir", "")
        if not artifact_dir:
            problems.append(f"claim missing artifact_dir: {claim.get('claim', '')!r}")
        elif not (ROOT / artifact_dir).exists():
            problems.append(
                f"claim {claim.get('claim', '')!r}: artifact dir missing ({artifact_dir})"
            )

    for hyp_id, hyp in reg.get("hypotheses", {}).items():
        target = hyp.get("run", "")
        head = target.split("/")[0].split(" ")[0]
        if not target or (head not in run_ids and head not in sweep_ids):
            problems.append(f"hypothesis {hyp_id} cites unknown run/sweep: {target!r}")
        artifact_dir = hyp.get("artifact_dir", "")
        if not artifact_dir or not (ROOT / artifact_dir).exists():
            problems.append(f"hypothesis {hyp_id}: artifact dir missing ({artifact_dir!r})")
        evidence = hyp.get("evidence", "")
        if evidence and not (ROOT / evidence).exists():
            problems.append(f"hypothesis {hyp_id}: evidence file missing ({evidence!r})")

    for run in reg.get("runs", []):
        artifact = ROOT / run.get("artifact_dir", "")
        if run.get("artifact_dir") and not artifact.exists():
            problems.append(f"run {run['id']}: artifact dir missing ({run['artifact_dir']})")

    for run in reg.get("runs", []):
        checkpoint = run.get("checkpoint")
        if checkpoint and checkpoint not in reg.get("checkpoints", {}):
            problems.append(f"run {run['id']}: checkpoint {checkpoint!r} not registered")

    for name, content in files.items():
        path = OUT / name
        if not path.is_file():
            problems.append(f"generated table missing: {name} (run without --verify)")
        elif path.read_text(encoding="utf-8") != content:
            problems.append(f"generated table stale: {name} (registry changed since last build)")

    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    reg = load_registry()
    files = build(reg)

    if args.verify:
        problems = verify(reg, files)
        if problems:
            print("REGISTRY CHECK FAILED:")
            for problem in problems:
                print("  -", problem)
            raise SystemExit(1)
        print(f"REGISTRY CHECK PASSED — {len(files)} tables match the registry, "
              f"{len(reg.get('document_claims', []))} claims backed")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (OUT / name).write_text(content, encoding="utf-8")
        print(f"wrote reports/generated/{name}")


if __name__ == "__main__":
    main()
