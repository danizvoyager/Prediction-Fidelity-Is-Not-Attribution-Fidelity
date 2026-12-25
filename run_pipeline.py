"""Reproduce the results of the paper "Explaining Image Classifier Decisions by Two Stage Frequency Domain System Identification".

The study runs SECTION BY SECTION, in the order of the presentation and the report:
    1 Spatial-frequency representation   2 Global system identification   3 Local system identification
    4 Grey-box explanation               5 Decision analysis               6 Experimental validation
Each (sub)section first runs its steps (the tests), then prints its results (summaries, tables, and the paths of its figures),
before the next one starts. The printed results are also written to workspace/section_report.txt.

    python run_pipeline.py --list                 show the sections, every step, its outputs and the paper item it produces
    python run_pipeline.py                        mode "figures" (default, ~1 h on a laptop CPU): rebuilds every paper figure and table
    python run_pipeline.py --mode figures         from the saved per-image results, recomputes spot-check images from the raw data,
                                                  and compares everything with Submission/Results (verification report)
    python run_pipeline.py --mode full            recomputes everything from the raw images (~40-60 h on a laptop CPU; resumable)
    python run_pipeline.py --mode full --only stage2_ident large_eval      run selected steps only
    python run_pipeline.py --verify-only          only compare the workspace with Submission/Results
    python run_pipeline.py --no-report            do not print the section results (the Kaggle notebook shows them itself)
    python run_pipeline.py --mode full --time-budget 11 --free-disk
                                                  resumable sessions (Kaggle): stop cleanly after 11 h, skip steps already
                                                  done (workspace/state/), delete multi-GB caches after their last consumer step

Locations (see sysid/paths.py): data from Submission/Data_set, outputs to ./workspace/results/<experiment>/ (same layout as
Submission/Results/), caches to ./workspace/work/.  Override with the environment variables SYSID_DATA and SYSID_WORKSPACE.
Every script is deterministic (fixed seeds); interrupted steps resume from their checkpoints when run again.
"""
import argparse
import fnmatch
import glob
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "sysid")
sys.path.insert(0, CODE)
from paths import DATA_DIR, HERE, WORK, RESULTS, PRECOMPUTED, SUBMISSION, WEIGHTS, dataset_dir  # noqa: E402

SAVED = os.environ.get("SYSID_SAVED_RESULTS") or os.path.join(SUBMISSION, "Results")

# id, script + arguments, result folders, paper item, approx. CPU hours (full mode), figures-mode policy
#   figures-mode policy: None = not run in figures mode (needs the multi-GB caches of full mode);
#   otherwise a list of glob patterns of saved files that are NOT restored, so that the step recomputes them from the raw data.
#   Summaries (summary*.txt) and figures (*.png) are never restored in figures mode: they are always regenerated.
# The steps are listed (and run) in the order of the sections of the presentation (see SECTIONS below).
STEPS = [
    # 1 Spatial-frequency representation
    ("zone_fft_yolo26", ["zone_fft_yolo26.py"], ["zone_fft26"], "6000-image split (4200/900/900) and feature-map caches; picks channel 685 for Sec. 5.1", 3.0, None),
    ("phase_shape", ["phase_shape_yolo26.py"], ["phase_shape"], "Figure 2 + phase/magnitude numbers (Sec. 5.1)", 0.1, ["*"]),
    # 2 Global system identification: Stage 2, then Stage 1
    ("stage2_ident", ["stage2_ident.py"], ["stage2_ident"], "Stage 2 identified exactly, R2 = 1.000000 (Sec. 5.2)", 1.5, None),
    ("ch_four_models", ["ch_four_models.py"], ["ch685_four_models"], "global image FFT -> feature-map FFT, M1-M4, central bins (Sec. 5.1)", 1.0, None),
    ("ch_four_models_fullband", ["ch_four_models_fullband.py"], ["ch685_four_models_fullband"], "same with all bins: best R2 0.30, -0.35 without DC (Sec. 5.1)", 1.5, None),
    ("top_channels_logits", ["top_channels_logits.py"], ["top_channels_logits"], "single-window FFT -> levels -> head: 0.432 / 0.607 (slides, progression figure)", 0.3, None),
    ("gabor_pc_logits", ["gabor_pc_logits.py"], ["gabor_pc_logits"], "Gabor-energy FNO, 6k images: 0.674 (slides, progression); PC variants train first and set its init", 2.0, None),
    ("stage2_head", ["stage2_head.py"], ["stage2_head"], "re-fitted head on the 6k Gabor FNO: 0.730 (slides, progression)", 0.2, None),
    ("full13k", ["full13k.py"], ["full13k"], "global Stage 1 on 13,394 images: FNO 72% (Sec. 5.3)", 5.0, None),
    ("full13k_big", ["full13k_big.py"], ["full13k"], "W96L3 FNO, member of the 5-model ensemble (Sec. 5.3)", 2.0, None),
    ("full13k_ens", ["full13k_ens.py"], ["full13k"], "FNO ensemble 74%, refitted head 80% (Sec. 5.3)", 2.5, None),
    ("full13k_models", ["full13k_models.py"], ["full13k"], "M1-M3 on 13k images: 35/39/61% (Sec. 5.3)", 1.0, None),
    ("report_figures", ["report_figures.py"], [], "presentation figure progression.png -> workspace/report/figures (Results/report_figures)", 0.01, []),
    # 3 Local system identification
    ("class_attribution", ["class_attribution.py"], ["class_attribution"], "measured ground truth, 24 images (Sec. 5.4, Table 2 optimum 0.42)", 0.8, []),
    ("local_ident", ["local_ident.py"], ["local_ident"], "direct local input-to-class identification, 0.66 (Sec. 5.3)", 0.4, []),
    ("chain_explain", ["chain_explain.py"], ["chain_explain"], "global cascade explanations (Table 2, rows 1-3)", 0.2, None),
    ("cascade_models", ["cascade_models.py"], ["cascade_models"], "global M1-M4 cascade explanations (Table 2, row 1)", 0.1, None),
    ("designed_excitation", ["designed_excitation.py"], ["designed_excitation"], "designed excitation (Table 2, row 2)", 3.0, None),
    ("incremental_ident", ["incremental_ident.py"], ["incremental_ident"], "incremental identification (Table 2, row 3)", 1.0, None),
    ("local_stage1", ["local_stage1.py"], ["local_stage1"], "local Stage 1 at the operating point, 0.66 (Table 2, row 4)", 0.4, []),
    ("local_families", ["local_families.py"], ["local_families"], "local M1-M4: 0.66/0.75/0.82/0.88 (Table 2, rows 4-7)", 0.7, []),
    # 4 Grey-box explanation (the baselines are computed here because the grey-box comparison needs them; shown in section 6)
    ("baselines", ["baselines.py"], ["baselines"], "Grad-CAM, IG, GxI, RISE, LIME on 24 images (Sec. 5.4)", 0.6, []),
    ("greybox_cascade", ["greybox_cascade.py"], ["greybox_cascade"], "grey-box cascade, Figure 4, Table 2 last row (Sec. 5.4-5.5)", 0.2, ["img_21.npz"]),
    ("local_families_table", ["local_families.py"], [], "local M1-M4 table again, now with the grey-box reference (per-image results cached: seconds)", 0.01, []),
    # 5 Decision analysis
    ("evidence_images", ["evidence_images.py"], [], "true/false decision overlays (slides; Submission/Attribution_maps) -> workspace/evidence_images", 0.2, []),
    ("evidence_images_all", ["evidence_images.py", "--all"], [], "same for every analysed image -> workspace/evidence_images/true, /false", 0.2, []),
    # 6 Experimental validation
    ("large_eval", ["large_eval.py"], ["large_eval"], "200 test images: Table 3, Figure 3 (Sec. 5.4)", 4.0, ["img_000.npz", "img_101.npz"]),
    ("sanity", ["sanity_randomization.py"], ["sanity"], "model randomisation, Figure 5 (Sec. 5.6)", 1.0, []),
    ("resnet50", ["resnet_explain.py"], ["resnet50"], "second architecture: ResNet-50 (Sec. 5.2, 5.6)", 3.0, []),
    ("colour", ["colour_explain.py"], ["colour"], "colour input, 74% luminance / 26% colour (Sec. 5.6)", 0.5, []),
    ("revision_checks", ["revision_checks.py"], ["revision_checks"], "IEEE version: path baseline, channel ablation (Figs. residuals, channel_ablation)", 1.0, []),
    ("fidelity_revision", ["fidelity_revision.py"], ["fidelity_revision"], "resubmission: image-conditioned global model, margin explanation, exact channel split (E1-E3)", 4.0, None),
    ("query_budget", ["query_budget.py"], ["query_budget"], "resubmission 2: same-image prediction vs attribution fidelity vs local queries, YOLO and ResNet-50; pixel-IG check (Q1-Q3)", 3.0, None),
    ("mask_control", ["mask_control.py"], ["mask_control"], "resubmission 3: mask-size control of the same-mask R2, image-bootstrap intervals (Q4-Q5)", 0.7, None),
]
NEVER_RESTORE = ["summary*.txt", "*.png"]

# The sections of the presentation: (title, question, [(subsection, steps = the tests, results printed after them)]).
# Results are paths relative to the workspace; *.txt/*.csv/*.md are printed, *.png are listed (open them from the workspace).
SECTIONS = [
    ("1. Spatial-frequency representation", "How should we represent image information for identification and explanation?", [
        ("Data split, zone-by-zone FFT, phase versus magnitude", ["zone_fft_yolo26", "phase_shape"],
         ["results/zone_fft26/summary.txt", "results/phase_shape/summary.txt", "results/phase_shape/examples.png",
          "results/phase_shape/accuracy.png"])]),
    ("2. Global system identification", "Can we identify the general input-output behaviour of the CNN?", [
        ("2.1 Stage 2: feature-map spectrum -> class logits (exactly linear on the DC bins)", ["stage2_ident"],
         ["results/stage2_ident/summary.txt", "results/stage2_ident/gains_vs_head.png", "results/stage2_ident/models.png",
          "results/stage2_ident/bins.png"]),
        ("2.2 Stage 1, one feature map: global image FFT -> feature-map FFT, M1-M4", ["ch_four_models", "ch_four_models_fullband"],
         ["results/ch685_four_models/comparison.csv", "results/ch685_four_models/radial_error.png",
          "results/ch685_four_models_fullband/comparison.csv", "results/ch685_four_models_fullband/radial_error.png",
          "results/ch685_four_models_fullband/maps.png"]),
        ("2.3 Stage 1 with local spectra: image -> channel levels -> class (6000 images)",
         ["top_channels_logits", "gabor_pc_logits", "stage2_head"],
         ["results/top_channels_logits/summary.txt", "results/top_channels_logits/accuracy.png", "results/gabor_pc_logits/summary.txt",
          "results/gabor_pc_logits/accuracy.png", "results/stage2_head/summary.txt"]),
        ("2.4 Stage 1, M1-M4 on the full Imagenette set (13,394 images); progression of the identified chain",
         ["full13k", "full13k_big", "full13k_ens", "full13k_models", "report_figures"],
         ["results/full13k/summary_models.txt", "results/full13k/summary_ens.txt", "results/full13k/models.png",
          "results/full13k/ensemble.png", "report/figures/progression.png"])]),
    ("3. Local system identification", "Why do global models fail to explain individual decisions, and can local identification help?", [
        ("3.1 Measured ground truth (24 images, 1176 band-region units); direct local identification (results in 3.3)",
         ["class_attribution", "local_ident"],
         ["results/class_attribution/summary.txt", "results/class_attribution/agreement.png", "results/class_attribution/deletion.png"]),
        ("3.2 Global models as explainers", ["chain_explain", "cascade_models", "designed_excitation", "incremental_ident"],
         ["results/chain_explain/summary.txt", "results/chain_explain/deletion.png", "results/cascade_models/summary.txt",
          "results/cascade_models/comparison.png", "results/designed_excitation/summary.txt", "results/designed_excitation/deletion.png",
          "results/incremental_ident/summary.txt", "results/incremental_ident/deletion.png"]),
        ("3.3 Local (operating-point) identification, four model families (grey-box reference added in section 4)",
         ["local_stage1", "local_families"],
         ["results/local_ident/summary.txt", "results/local_ident/deletion.png", "results/local_stage1/summary.txt",
          "results/local_stage1/deletion.png", "results/local_families/summary.txt", "results/local_families/comparison.png"])]),
    ("4. Grey-box explanation", "How can we trace a decision through frequency bands, spatial regions and internal feature maps?", [
        ("Grey-box cascade versus the reference methods; local-family table with the grey-box reference",
         ["baselines", "greybox_cascade", "local_families_table"],
         ["results/greybox_cascade/summary.txt", "results/greybox_cascade/deletion.png", "results/local_families/summary.txt"])]),
    ("5. Decision analysis", "Why does the classifier make correct and incorrect decisions?", [
        ("Evidence behind correct and incorrect decisions", ["evidence_images", "evidence_images_all"],
         ["results/greybox_cascade/img_21.png", "evidence_images/5_overview_true_false.png", "evidence_images/6_gallery_true.png",
          "evidence_images/6_gallery_false.png", "evidence_images/1_true_*.png", "evidence_images/2_false_*.png",
          "results/class_attribution/class_fingerprints.png", "work/evidence_images/table_all.md"])]),
    ("6. Experimental validation", "How faithful, model-dependent and generalisable is the proposed explanation?", [
        ("6.1 Band-space attribution versus spatial methods, 24 images (computed in section 4)", [],
         ["results/baselines/examples.png", "results/baselines/unit_deletion.png", "results/baselines/pixel_curves.png"]),
        ("6.2 Faithfulness on 200 test images", ["large_eval"],
         ["results/large_eval/summary.txt", "results/large_eval/unit_deletion.png", "results/large_eval/pixel_auc.png"]),
        ("6.3 Model dependence (parameter randomisation) and transfer (ResNet-50, colour)", ["sanity", "resnet50", "colour"],
         ["results/sanity/summary.txt", "results/sanity/sanity.png", "results/resnet50/summary.txt", "results/resnet50/unit_deletion.png",
          "results/colour/summary.txt", "results/colour/colour_share.png"]),
        ("6.4 Additional checks (journal revision): path baseline, residuals, channel ablation", ["revision_checks"],
         ["results/revision_checks/summary.txt", "results/revision_checks/residuals.png", "results/revision_checks/channel_ablation.png"]),
        ("6.5 Resubmission: prediction vs attribution fidelity (E1-E3)", ["fidelity_revision"],
         ["results/fidelity_revision/summary.txt", "results/fidelity_revision/e1_deletion.png", "results/fidelity_revision/e2_margin.png",
          "results/fidelity_revision/e3_joint.png"]),
        ("6.6 Resubmission 2: same-image fidelity, local queries, ResNet-50 (Q1-Q3)", ["query_budget"],
         ["results/query_budget/summary.txt", "results/query_budget/qb_yolo.png", "results/query_budget/qb_resnet.png"]),
        ("6.7 Resubmission 3: mask-size control, image-level uncertainty (Q4-Q5)", ["mask_control"],
         ["results/mask_control/summary.txt", "results/mask_control/mc_yolo.png", "results/mask_control/mc_resnet.png"])]),
]

# --free-disk: multi-GB caches in workspace/work/ and the last step that reads them (deleted once that step is done)
CACHE_LAST_USE = {
    "ch_four_models_fullband": ["gray224.npy"],
    "top_channels_logits": ["stft448_w32.npy"],
    "gabor_pc_logits": ["gabor448_pc.npy"],
    "chain_explain": ["zone26_feats.npy", "gabor448.npy"],
    "incremental_ident": ["full13k_gaborE.npy", "dx_feats.npy"],
    "resnet50": ["sanity_id_imgs.npy"],
}
STATE = os.path.join(HERE, "state")
STEP_IDS = [s[0] for s in STEPS]
assert [x for _, _, subs in SECTIONS for _, ids, _ in subs for x in ids] == STEP_IDS, "SECTIONS and STEPS must list the same steps in the same order"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)                     # instant and no extra disk space when on the same drive
    except OSError:
        shutil.copy2(src, dst)


def restore_precomputed():
    """caches that figures mode needs instead of the multi-GB feature files of full mode"""
    n = 0
    for f in glob.glob(os.path.join(PRECOMPUTED, "**", "*.*"), recursive=True):
        link_or_copy(f, os.path.join(WORK, os.path.basename(f))); n += 1
    log(f"precomputed caches available in {WORK}: {n} files")


def restore_saved(step):
    sid, _, folders, _, _, policy = step
    for d in folders:
        src = os.path.join(SAVED, d)
        if not os.path.isdir(src):
            raise FileNotFoundError(f"saved results missing: {src}")
        for f in glob.glob(os.path.join(src, "**", "*"), recursive=True):
            if os.path.isdir(f):
                continue
            rel = os.path.relpath(f, src); base = os.path.basename(f)
            if any(fnmatch.fnmatch(base, p) for p in NEVER_RESTORE + list(policy)):
                continue
            link_or_copy(f, os.path.join(RESULTS, d, rel))


def run_step(step, logdir, timeout=None):
    """returns "ok", "failed" or "timeout" (the step was stopped because the session time budget ran out)"""
    sid, cmd = step[0], step[1]
    os.makedirs(logdir, exist_ok=True); lf = os.path.join(logdir, f"{sid}.log")
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUNBUFFERED="1", MPLBACKEND="Agg",
               SYSID_DATA=DATA_DIR, SYSID_WORKSPACE=HERE, PYTHONIOENCODING="utf-8")
    t0 = time.time(); log(f"[{sid}] python {' '.join(cmd)}  (log: {lf})")
    with open(lf, "a", encoding="utf-8") as fh:                # appended: a resumed step keeps the log of the earlier run
        fh.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} python {' '.join(cmd)}" + "\n"); fh.flush()
        r = subprocess.Popen([sys.executable, os.path.join(CODE, cmd[0])] + cmd[1:], cwd=CODE, env=env, stdout=fh, stderr=subprocess.STDOUT)
        stopped = False
        try:
            r.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            r.kill(); r.wait(); stopped = True
            fh.write("===== stopped: session time budget reached (the step resumes from its checkpoints next time)\n")
    if stopped:
        log(f"[{sid}] stopped after {time.time() - t0:.0f}s: time budget reached")
        return "timeout"
    dt = time.time() - t0
    if r.returncode != 0:
        tail = open(lf, encoding="utf-8", errors="replace").read().splitlines()[-25:]
        log(f"[{sid}] FAILED after {dt:.0f}s (exit {r.returncode}); last lines of the log:"); print("\n".join(tail))
        return "failed"
    log(f"[{sid}] ok ({dt:.0f}s)")
    return "ok"


def free_disk(done_ids):
    for sid, files in CACHE_LAST_USE.items():
        if sid in done_ids:
            for n in files:
                p = os.path.join(WORK, n)
                if os.path.exists(p):
                    log(f"free disk: {n} ({os.path.getsize(p) / 1e9:.1f} GB) is no longer needed after {sid}")
                    os.remove(p)


def run_full(steps, logdir, t_end, free):
    """full mode: steps in order, done markers in workspace/state/, optional deadline t_end (time.time() value, None = no limit);
    stops at the first failure. Returns 0 (all done), 1 (a step failed) or 3 (time budget used up; run again to continue)."""
    os.makedirs(STATE, exist_ok=True)
    done = {f[:-5] for f in os.listdir(STATE) if f.endswith(".done")}
    for s in steps:
        if s[0] in done:
            log(f"[{s[0]}] already done (workspace/state/{s[0]}.done)")
            continue
        left = None if t_end is None else t_end - time.time()
        if left is not None and left < 60:
            log("time budget reached before the next step")
            return 3
        r = run_step(s, logdir, timeout=left)
        if r == "timeout":
            return 3
        if r == "failed":
            log(f"FAILED step: {s[0]}")
            return 1
        open(os.path.join(STATE, s[0] + ".done"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        done.add(s[0])
        if free:
            free_disk(done)
    return 0


# ------------------------------------------------------------------------------------------------ verification
def _num_tokens(line):
    import re
    return re.findall(r"[-+]?\d*\.\d+(?:e[-+]?\d+)?|[-+]?\d+(?:e[-+]?\d+)?", line)


def compare_text(a, b):
    """returns (identical, max abs numeric difference, number of differing lines)"""
    la, lb = a.strip().splitlines(), b.strip().splitlines()
    if la == lb:
        return True, 0.0, 0
    dmax, ndiff = 0.0, 0
    for x, y in zip(la, lb):
        if x == y:
            continue
        ndiff += 1
        tx, ty = _num_tokens(x), _num_tokens(y)
        if len(tx) != len(ty):
            dmax = float("inf"); continue
        for p, q in zip(tx, ty):
            try:
                dmax = max(dmax, abs(float(p) - float(q)))
            except ValueError:
                dmax = float("inf")
    ndiff += abs(len(la) - len(lb))
    if len(la) != len(lb):
        dmax = float("inf")
    return False, dmax, ndiff


def compare_npz(a, b):
    import numpy as np
    A, B = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
    dmax = 0.0
    for k in B.files:
        if k not in A.files:
            return float("inf")
        x, y = A[k], B[k]
        if x.dtype.kind in "fciub" and y.dtype.kind in "fciub" and x.shape == y.shape:
            if x.size:
                dmax = max(dmax, float(np.nanmax(np.abs(x.astype(np.complex128) - y.astype(np.complex128)))))
        elif str(x) != str(y) and k != "path":
            return float("inf")
    return dmax


def verify(steps, out):
    if not os.path.isdir(SAVED):
        log(f"no saved results at {SAVED}: comparison skipped")
        return True
    lines = [f"Verification of {HERE}", f"against the saved results in {SAVED}", ""]
    ok_all = True
    for sid, _, folders, item, _, _ in steps:
        for d in folders:
            new, old = os.path.join(RESULTS, d), os.path.join(SAVED, d)
            if not os.path.isdir(new):
                continue
            for f in sorted(glob.glob(os.path.join(old, "summary*.txt"))):
                g = os.path.join(new, os.path.basename(f))
                if not os.path.exists(g):
                    continue
                same, dmax, nd = compare_text(open(g, encoding="utf-8", errors="replace").read(),
                                              open(f, encoding="utf-8", errors="replace").read())
                verdict = "IDENTICAL" if same else (f"numbers differ by at most {dmax:.3g} on {nd} lines" if dmax != float("inf")
                                                    else f"text differs on {nd} lines")
                ok_all &= same or dmax <= 0.0051
                lines.append(f"[{sid}] {d}/{os.path.basename(f)}: {verdict}")
            for pol in (steps_policy(sid) or []):
                for f in sorted(glob.glob(os.path.join(old, pol))):
                    if not f.endswith(".npz"):
                        continue
                    g = os.path.join(new, os.path.basename(f))
                    if os.path.exists(g):
                        dm = compare_npz(g, f); ok_all &= dm < 1e-3
                        lines.append(f"[{sid}] {d}/{os.path.basename(f)} recomputed from the raw image: max abs difference {dm:.3g}")
            pngs = [os.path.basename(p) for p in glob.glob(os.path.join(old, "*.png"))]
            made = [p for p in pngs if os.path.exists(os.path.join(new, p))]
            if pngs:
                lines.append(f"[{sid}] {d}: {len(made)}/{len(pngs)} saved figures regenerated")
    lines += ["", "OVERALL: " + ("all regenerated summaries agree with the saved results" if ok_all else "differences found (see above)")]
    txt = "\n".join(lines); print(txt)
    open(out, "w", encoding="utf-8").write(txt + "\n")
    return ok_all


def steps_policy(sid):
    return next(s[5] for s in STEPS if s[0] == sid)


# ------------------------------------------------------------------------------------------------ section results
REPORT = os.path.join(HERE, "section_report.txt")


def out(text, fh):
    print(text, flush=True)
    if fh:
        fh.write(text + "\n"); fh.flush()


def report(results, fh):
    """prints the results of one (sub)section: tables in full, figures as paths. A result that this run did not produce
    (figures mode does not recompute the full-only steps) is taken from the saved results of the submission (SAVED), marked as such."""
    for pat in results:
        found = sorted(os.path.normpath(f) for f in glob.glob(os.path.join(HERE, pat)))
        src = "workspace"
        if not found and pat.startswith("results/"):
            found = sorted(os.path.normpath(f) for f in glob.glob(os.path.join(SAVED, pat[len("results/"):])))
            src = "saved result of the submission: not produced in this workspace"
        if not found:
            out(f"  (not available yet: {pat})", fh); continue
        for f in found:
            if f.endswith(".png"):
                out(f"  figure: {f}" + ("" if src == "workspace" else f"   [{src}]"), fh)
            else:
                out(f"  ----- {os.path.relpath(f, HERE) if src == 'workspace' else f}" + ("" if src == "workspace" else f"   [{src}]"), fh)
                out("\n".join("  " + l for l in open(f, encoding="utf-8", errors="replace").read().rstrip().splitlines()), fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["figures", "full"], default="figures")
    ap.add_argument("--only", nargs="+", choices=STEP_IDS, help="run only these steps")
    ap.add_argument("--list", action="store_true", help="list the sections and steps and exit")
    ap.add_argument("--verify-only", action="store_true", help="only compare the workspace with the saved results")
    ap.add_argument("--time-budget", type=float, default=None, help="full mode: stop after this many hours (exit code 3 = run again)")
    ap.add_argument("--free-disk", action="store_true", help="full mode: delete multi-GB caches after the last step that reads them")
    ap.add_argument("--redo", action="store_true", help="full mode: ignore the done markers in workspace/state/")
    ap.add_argument("--no-report", action="store_true", help="do not print the results after each section")
    a = ap.parse_args()
    by_id = {s[0]: s for s in STEPS}
    if a.list:
        for title, question, subs in SECTIONS:
            print(f"\n{title} -- {question}")
            for sub, ids, _ in subs:
                print(f"  {sub}")
                for sid in ids:
                    _, cmd, folders, item, hours, pol = by_id[sid]
                    print(f"    {sid:25s} {' '.join(cmd):30s} -> results/{','.join(folders):27s} "
                          f"{'figures+full' if pol is not None else 'full only':12s} ~{hours:.1f} h  | {item}")
        return 0
    runnable = lambda sid: (a.only is None or sid in a.only) and (a.mode == "full" or by_id[sid][5] is not None)
    steps = [s for s in STEPS if runnable(s[0])]
    logdir = os.path.join(HERE, "logs")
    log(f"mode {a.mode}: {len(steps)} steps in {len(SECTIONS)} sections; data {DATA_DIR}; workspace {HERE}")
    if not os.path.exists(WEIGHTS):
        log(f"missing model weights {WEIGHTS}"); return 1
    dataset_dir()
    if not a.verify_only:
        if a.mode == "figures":
            restore_precomputed()
            for s in steps:
                restore_saved(s)
        if a.mode == "full" and a.redo and os.path.isdir(STATE):
            shutil.rmtree(STATE)
        t_end = time.time() + a.time_budget * 3600 if a.time_budget else None
        os.makedirs(HERE, exist_ok=True)
        fh = None if a.no_report else open(REPORT, "w", encoding="utf-8")
        failed, rc = [], 0
        for title, question, subs in SECTIONS:
            active = [(sub, ids, res) for sub, ids, res in subs if a.only is None or any(i in a.only for i in ids)]
            if not active:
                continue
            out(f"\n{'=' * 110}\n{title}\n{question}\n{'=' * 110}", fh)
            for sub, ids, res in active:
                todo = [by_id[i] for i in ids if runnable(i)]
                out(f"\n--- {sub}\n    test: " + (", ".join(s[0] for s in todo) if todo else
                                                   ("none in this mode" if ids else "none (computed earlier)")), fh)
                if a.mode == "full":
                    rc = run_full(todo, logdir, t_end, a.free_disk)
                else:
                    failed += [s[0] for s in todo if run_step(s, logdir) != "ok"]
                if not a.no_report:
                    out(f"    results:", fh); report(res, fh)
                if rc:
                    break
            if rc:
                break
        if fh:
            fh.close(); log(f"section results written to {REPORT}")
        if rc == 3:
            n = len([f for f in os.listdir(STATE) if f.endswith(".done")])
            log(f"session time budget used: {n}/{len(STEPS)} steps done; run again to continue")
            return 3
        if rc:
            return rc
        if failed:
            log(f"FAILED steps: {failed}"); return 1
    ok = verify(steps, os.path.join(HERE, "verification_report.txt"))
    log(f"finished; verification report: {os.path.join(HERE, 'verification_report.txt')}")
    return 0 if ok or a.mode == "full" else 2


if __name__ == "__main__":
    sys.exit(main())
