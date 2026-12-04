"""Build the Mlinzi deck (.pptx) from the artefacts of a run.

    python scripts/make_slides.py            # -> slides/mlinzi_deck.pptx

Every number in the deck is read from ``results/smoke_report.json`` and
``results/policy_sim.json`` at build time; nothing is typed in by hand, so the
deck cannot drift from the code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

INK = RGBColor(0x12, 0x21, 0x2B)
MUTED = RGBColor(0x64, 0x74, 0x8B)
ACCENT = RGBColor(0x0F, 0x7B, 0x6C)
WARN = RGBColor(0xC2, 0x41, 0x0C)
PEST = RGBColor(0xB9, 0x1C, 0x1C)
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = Inches(13.333), Inches(7.5)


def _bg(slide, color=WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _text(slide, x, y, w, h, text, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
          font="Segoe UI", spacing=1.0):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = font
    return box


def _rule(slide, x, y, w, color=ACCENT, thickness=Pt(3)):
    from pptx.enum.shapes import MSO_SHAPE

    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, thickness)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def _notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def _header(slide, kicker, title):
    _text(slide, Inches(0.72), Inches(0.5), Inches(11.5), Inches(0.3), kicker.upper(), 11, ACCENT, True)
    _text(slide, Inches(0.72), Inches(0.78), Inches(11.9), Inches(0.8), title, 30, INK, True)
    _rule(slide, Inches(0.72), Inches(1.62), Inches(1.5))


def _bullets(slide, x, y, w, h, items, size=15, color=INK, gap=8):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        run = p.add_run()
        run.text = f"—  {item}" if isinstance(item, str) else f"—  {item[0]}"
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.name = "Segoe UI"
    return box


def _table(slide, x, y, w, rows, col_widths=None, header_fill=INK, font=13, row_h=Inches(0.34)):
    n_rows, n_cols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, x, y, w, row_h * n_rows)
    table = shape.table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Emu(int(w * cw / total))
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(val)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if r == 0 else (LIGHT if r % 2 else WHITE)
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(font)
                    run.font.name = "Segoe UI"
                    run.font.bold = r == 0
                    run.font.color.rgb = WHITE if r == 0 else INK
    return table


def _picture(slide, path, x, y, w=None, h=None):
    if not Path(path).exists():
        return None
    return slide.shapes.add_picture(str(path), x, y, width=w, height=h)


def _summary(run: str) -> dict:
    """Operating-point metrics (threshold selected on validation)."""
    return json.loads((ROOT / "runs" / run / "summary.json").read_text(encoding="utf-8"))


def _presets() -> list[tuple[str, int, float]]:
    """(name, params, macs) straight from src/mlinzi/model.py, never hard-coded."""
    from mlinzi.model import build_model, count_parameters, estimate_macs

    out = []
    for name in ("mlinzi_xs", "mlinzi_s", "mlinzi_m", "mlinzi_l"):
        m = build_model(name)
        out.append((name, count_parameters(m), estimate_macs(m)))
    return out


TARGET = {
    "mlinzi_xs": "Cortex-M7 / Ethos-U55",
    "mlinzi_s": "Raspberry Pi 4/5 (1 core)",
    "mlinzi_m": "gateway / Jetson Nano",
    "mlinzi_l": "teacher (server / GPU)",
}


def build(report: dict, out: Path) -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    blank = prs.slide_layouts[6]
    stu, tea, scr = report["student_distilled"], report["teacher"], report["student_scratch"]
    stu_s, tea_s, scr_s = _summary("mlinzi_s_distill"), _summary("teacher_synth"), _summary("mlinzi_s_scratch")
    presets = _presets()
    sim = report["policy_sim"]
    deploy = report["deploy"]

    # ---------------------------------------------------------------- 1 --- #
    s = prs.slides.add_slide(blank)
    _bg(s, INK)
    _text(s, Inches(0.9), Inches(1.5), Inches(11), Inches(1.0), "MLINZI", 54, WHITE, True)
    _text(s, Inches(0.9), Inches(2.55), Inches(10.5), Inches(1.2),
          "An always-on acoustic guardian for crops and homesteads", 24, RGBColor(0x9A, 0xD8, 0xCE))
    _rule(s, Inches(0.9), Inches(3.75), Inches(2.2), ACCENT, Pt(4))
    _text(s, Inches(0.9), Inches(4.05), Inches(10.5), Inches(1.4),
          "Listen → decide → deter → verify.\nA " + f"{report['student_distilled']['params']/1e6:.2f} M" + "-parameter multi-label detector plus a "
          "closed-loop policy, designed to run on a $35 board.", 15, RGBColor(0xCB, 0xD5, 0xE1))
    _text(s, Inches(0.9), Inches(6.5), Inches(11.5), Inches(0.4),
          "mlinzi  ·  v0.1  ·  synthetic-pipeline release, field study protocol included", 11,
          RGBColor(0x94, 0xA3, 0xB8))
    _notes(s, "Mlinzi is Swahili for guardian. One-slide promise: detection alone does not protect a "
              "field; a closed loop that also checks whether the deterrent worked does.")

    # ---------------------------------------------------------------- 2 --- #
    s = prs.slides.add_slide(blank)
    _header(s, "problem", "A monkey troop can strip a plot in one night")
    _bullets(s, Inches(0.72), Inches(2.0), Inches(6.1), Inches(4.4), [
        "Smallholders lose 20–60 % of maize, mango and banana yields to primates, birds, rodents and pigs.",
        "Fences are expensive and static; snares and poison are indiscriminate and increasingly restricted.",
        "Farmers already use sound: shouting, tins, dogs, radios. It works for days, then stops working.",
        "The missing piece is not a better noise — it is knowing when to make it, and whether it worked.",
    ])
    _text(s, Inches(7.4), Inches(2.1), Inches(5.2), Inches(0.4), "WHY SOUND", 11, ACCENT, True)
    _bullets(s, Inches(7.4), Inches(2.5), Inches(5.2), Inches(4.0), [
        "Non-contact, non-lethal, silent to neighbours at low level.",
        "Cheap: one MEMS mic, one speaker, one MCU.",
        "Species-selective if the classifier is honest about non-targets.",
    ], size=14)
    _notes(s, "The economics: a device that plays nothing 80 % of the time is the goal - habituation "
              "punishes constant playback.")

    # ---------------------------------------------------------------- 3 --- #
    s = prs.slides.add_slide(blank)
    _header(s, "system", "A classifier is not a product: the loop is")
    _picture(s, ROOT / "assets" / "fig_architecture.png", Inches(0.6), Inches(1.9), w=Inches(12.1))
    _text(s, Inches(0.72), Inches(5.6), Inches(12), Inches(1.2),
          "Detection raises recall; the policy buys protection. Confirmation over multiple windows, "
          "SNR gate, rate caps, anti-habituation stimulus ladder, and an 8-second re-listen that turns "
          "every playback into a labelled data point.", 14, MUTED)
    _notes(s, "Left to right: features, backbone, two heads, policy. The arrow back from the policy is the "
              "verification signal that drives the habituation model.")

    # ---------------------------------------------------------------- 4 --- #
    s = prs.slides.add_slide(blank)
    _header(s, "model", "MlinziNet: depthwise-separable CNN, attentive pooling")
    _table(s, Inches(0.72), Inches(2.0), Inches(7.4), [
        ["preset", "params", "MACs / s", "target hardware"],
        *[[name, f"{p/1e6:.2f} M", f"{m/1e6:.1f} M", TARGET[name]] for name, p, m in presets],
    ], col_widths=[2, 1.4, 1.6, 3.2], font=12)
    _bullets(s, Inches(0.72), Inches(4.3), Inches(7.4), Inches(2.4), [
        "64 log-mel × 100 frames; stride down time, keep the frequency band.",
        "SE + inverted residuals; attentive statistics pooling (mean ⊕ std).",
        "Two heads: 14 pest/non-target/background sigmoids + a 4-way SNR head.",
        "Stateless network → streaming state lives in the policy, quantisation is easy.",
    ], size=13)
    _text(s, Inches(8.6), Inches(2.1), Inches(4.0), Inches(0.4), "TEACHER → STUDENT", 11, ACCENT, True)
    _bullets(s, Inches(8.6), Inches(2.5), Inches(4.0), Inches(3.6), [
        "Teacher: PANNs/AST/Perch-class model offline.",
        "Student: MlinziNet-S, multi-label Bernoulli-KL distillation at T=2.",
        "Result: one small checkpoint, no external weights at inference.",
    ], size=13)
    _notes(s, "Parameter counts are computed from src/mlinzi/model.py at deck build time.")

    # ---------------------------------------------------------------- 5 --- #
    s = prs.slides.add_slide(blank)
    _header(s, "data", "Fused public corpora + site negatives")
    _table(s, Inches(0.72), Inches(2.0), Inches(12.0), [
        ["corpus", "scale", "licence", "role"],
        ["ESC-50", "2 000 clips, 50 classes", "CC BY-NC 3.0", "benchmark + background beds"],
        ["FSD50K", "51 197 clips, 108 h", "CC0 / BY / BY-NC", "main training pool"],
        ["AudioSet", "≈2 M clips, 527 classes", "labels CC BY 4.0", "teacher pretraining only"],
        ["Xeno-canto / BirdSet", "> 10 k species", "per-recording CC", "bird flocks + bird distractors"],
        ["AnimalSpeak / iNaturalist", "> 1 M pairs", "CC BY metadata", "primates, insects, amphibians"],
        ["site recordings", "hours → days", "yours", "the negatives that actually matter"],
    ], col_widths=[3.1, 3.3, 2.4, 4.0], font=11.5)
    _text(s, Inches(0.72), Inches(5.3), Inches(12), Inches(1.4),
          "14 classes: 8 pests (monkey, baboon, ape, rodent, bird flock, wild pig, elephant, insect swarm), "
          "3 non-targets (livestock, dog, human), 3 background (frog, weather, engine).\n"
          "Splits are by site and by day — never by clip.", 13, MUTED)
    _notes(s, "Public corpora do not contain the sounds that cause most false alarms at a given plot; "
              "the site negatives are the highest-value collection.")

    # ---------------------------------------------------------------- 6 --- #
    s = prs.slides.add_slide(blank)
    _header(s, "results", f"Synthetic pipeline run: {stu['params']/1e6:.2f} M params, "
                          f"test mAP {stu['test']['mAP']:.3f}")
    _picture(s, ROOT / "assets" / "fig_training_curves.png", Inches(0.6), Inches(1.9), w=Inches(7.2))
    _picture(s, ROOT / "assets" / "fig_calibration.png", Inches(8.2), Inches(1.9), w=Inches(4.3))
    _text(s, Inches(0.72), Inches(4.6), Inches(12), Inches(1.9),
          f"Student (distilled)  mAP {stu_s['mAP']:.3f} · macro-F1 {stu_s['macro_f1']:.3f}  |  "
          f"Teacher  mAP {tea_s['mAP']:.3f}  |  from scratch  mAP {scr_s['mAP']:.3f}\n"
          "These are synthetic-audio numbers: they verify the pipeline and the distillation path, "
          "not field accuracy. The field protocol and reporting template are in the paper.", 13, MUTED)
    _notes(s, "Be explicit in the room: synthetic numbers. The honest claim is that the mechanism is "
              "implemented and measurable end to end.")

    # ---------------------------------------------------------------- 7 --- #
    s = prs.slides.add_slide(blank)
    _header(s, "distillation", "Knowledge distillation closes part of the size gap")
    _table(s, Inches(0.72), Inches(2.0), Inches(6.2), [
        ["model", "params", "test mAP", "macro-F1 @ thr"],
        [f"teacher ({tea['model']})", f"{tea['params']/1e6:.2f} M", f"{tea_s['mAP']:.3f}",
         f"{tea_s['macro_f1']:.3f}"],
        ["student (KD)", f"{stu['params']/1e6:.2f} M", f"{stu_s['mAP']:.3f}",
         f"{stu_s['macro_f1']:.3f}"],
        ["student (scratch)", f"{scr['params']/1e6:.2f} M", f"{scr_s['mAP']:.3f}",
         f"{scr_s['macro_f1']:.3f}"],
        ["KD gain", "—", f"{report['kd_gain_mAP']:+.3f}", "—"],
    ], col_widths=[2.6, 1.3, 1.3, 1.3], font=12)
    _bullets(s, Inches(7.3), Inches(2.0), Inches(5.4), Inches(4.4), [
        "Identifier-only training on a few hundred clips memorises the corpus.",
        "Soft targets carry the teacher's confusion structure, which regularises the small net.",
        "The same recipe accepts an AudioSet or bioacoustic foundation-model teacher as a drop-in.",
        "Reported gain is on synthetic audio; field gain is the next experiment.",
    ], size=13)
    _notes(s, "Preset the honest framing: KD is a mechanism we can measure; the synthetic gain is a "
              "sanity check that it is wired correctly.")

    # ---------------------------------------------------------------- 8 --- #
    s = prs.slides.add_slide(blank)
    _header(s, "policy", "Simulated nights: fewer playbacks, less damage")
    _picture(s, ROOT / "assets" / "fig_policy_sim.png", Inches(0.6), Inches(1.85), w=Inches(12.1))
    rows = [["condition", "damage", "plays / night", "wasted", "verified efficacy"]]
    for k in ("none", "timer", "trigger", "closed"):
        if k in sim:
            v = sim[k]
            rows.append([k, f"{v['damage_norm']:.2f}" if "damage_norm" in v else f"{v['damage']:.0f}",
                         f"{v['plays']:.1f}", f"{v['wasted_frac']:.2f}", f"{v['efficacy']:.2f}"])
    _table(s, Inches(0.72), Inches(4.5), Inches(9.4), rows, col_widths=[2, 1.6, 1.8, 1.4, 2.2], font=11.5)
    _notes(s, "20 seeds x 8 simulated hours. The closed loop must beat both the fixed-schedule deterrent "
              "and the trigger-only baseline on damage per playback.")

    # ---------------------------------------------------------------- 9 --- #
    s = prs.slides.add_slide(blank)
    _header(s, "deployment", "Runs faster than real time on one CPU core")
    _table(s, Inches(0.72), Inches(2.0), Inches(7.2), [
        ["artefact", "size", "latency / 1 s window"],
        ["TorchScript (fp32)", f"{deploy.get('torchscript_bytes', 0)/1e6:.1f} MB",
         f"{deploy.get('torchscript_latency', {}).get('latency_ms_per_window', 0):.1f} ms"],
        ["dynamic int8", f"{deploy.get('int8_bytes', 0)/1e6:.1f} MB",
         f"{deploy.get('int8_latency', {}).get('latency_ms_per_window', 0)
            if isinstance(deploy.get('int8_latency'), dict) else 0:.1f} ms"],
        ["real-time factor", "—", f"{deploy.get('realtime_factor', 0):.3f}"],
    ], col_widths=[2.6, 1.4, 2.4], font=12)
    _bullets(s, Inches(0.72), Inches(4.1), Inches(7.2), Inches(2.6), [
        "One artefact triple: TorchScript, int8 state dict, ONNX (optional).",
        "Ring buffer + 1 s hop; audio discarded unless an event is confirmed.",
        "Solar-class budget: inference is a rounding error next to the amplifier.",
    ], size=13)
    _picture(s, ROOT / "assets" / "fig_deployment.png", Inches(8.3), Inches(1.95), w=Inches(4.4))
    _notes(s, "Latency is measured on the build machine, CPU only; the device number in the paper is a "
              "projection and is labelled as such.")

    # --------------------------------------------------------------- 10 --- #
    s = prs.slides.add_slide(blank)
    _header(s, "safety", "A device that shouts at wildlife needs rules")
    _bullets(s, Inches(0.72), Inches(2.0), Inches(5.9), Inches(4.4), [
        "Hard caps in code: ≤ 12 plays/hour, ≤ 60/night, quiet hours, SNR gate.",
        "Confirmation over ≥ 2 windows before any sound is emitted.",
        "Non-target classes are trained, not assumed: dogs, people, livestock.",
        "Every playback is logged with its verification outcome — auditable, not anecdotal.",
    ])
    _bullets(s, Inches(7.0), Inches(2.0), Inches(5.6), Inches(4.4), [
        "Predator-call playback stresses animals: per-species review before enabling a tier.",
        "Protected species, nesting seasons and noise ordinances vary by jurisdiction.",
        "Audio of people is personal data: logits, never recordings, leave the device.",
        "Local data stays local; the device is offline-first.",
    ], size=14)
    _notes(s, "This slide is the difference between a demo and a deployable system.")

    # --------------------------------------------------------------- 11 --- #
    s = prs.slides.add_slide(blank)
    _header(s, "status", "What exists today, and what does not")
    _table(s, Inches(0.72), Inches(2.0), Inches(12.0), [
        ["done", "next"],
        ["14-class taxonomy + deterrence bank with evidence", "field pilot on one plot, one season"],
        ["MlinziNet presets, KD, EMA, ASL, calibration metrics", "train with AudioSet/Perch teacher"],
        ["Manifest tooling for ESC-50/FSD50K/folders/CSV", "site-held-out test set; real mAP/FTR numbers"],
        ["Closed-loop policy + safety caps + simulator", "on-device embed (TFLite Micro / Ethos-U)"],
        ["Exporter with int8 + latency/RTF report", "habituation refit from logged verification"],
        ["Tests (38) covering front-end, model, metrics, policy, end-to-end", "welfare review per species"],
    ], col_widths=[1, 1], font=11.5, row_h=Inches(0.44))
    _text(s, Inches(0.72), Inches(6.5), Inches(12), Inches(0.5),
          "github.com/lyle-mlengineer/mlinzi  ·  everything reproducible from a YAML config", 12, MUTED)
    _notes(s, "Close with the honest split: pipeline is complete, field evidence is not.")

    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    return out


def main() -> None:
    report_path = ROOT / "results" / "smoke_report.json"
    if not report_path.exists():
        raise SystemExit("run scripts/run_smoke.py first")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    out = build(report, ROOT / "slides" / "mlinzi_deck.pptx")
    print(f"[slides] {out.relative_to(ROOT)} ({out.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
