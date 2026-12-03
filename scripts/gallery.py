"""Build the standalone listening document from published audio and model outputs."""

import argparse
import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path
import soundfile as sf


def player(path, label):
    if path.suffix == ".mp3":
        raw = path.read_bytes()
    else:
        samples, sr = sf.read(path, dtype="float32")
        out = BytesIO()
        sf.write(out, samples, sr, format="MP3")
        raw = out.getvalue()
    data = base64.b64encode(raw).decode("ascii")
    return f'<audio controls preload="none" aria-label="{escape(label)}" src="data:audio/mpeg;base64,{data}"></audio>'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("examples", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = [
        json.loads(line)
        for line in (a.examples / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    source = json.loads((a.examples / "source.json").read_text())
    sections = []
    links = []
    for r in rows:
        key = r["id"]
        m = next(c for c in source["clips"] if c["file"] == r["audio"])
        prediction = a.examples / "predictions" / (key + ".json")
        count = len(m["annotated_participants"])
        body = [
            f'<section id="{escape(key)}"><h2>{count} annotated participants</h2>',
            f"<p>Meeting {escape(m['meeting'])}, {m['start']}–{m['end']} s. Enrollment roster: {escape(', '.join(r['roster']))}.</p>",
            player(a.examples / (key + ".mp3"), key),
        ]
        if prediction.is_file():
            obj = json.loads(prediction.read_text())
            labels = [t["speaker"]["label"] for t in obj["turns"]]
            speakers = ", ".join(dict.fromkeys(labels)) or "No aligned turns"
            body.extend(
                [
                    f"<p>Verification method: {escape(obj['verification']['method'])}. Predicted labels: {escape(speakers)}.</p>",
                    "<h3>Predicted performance transcript</h3>",
                    "<pre>"
                    + escape(obj["inline"] or "No aligned words or detected bursts.")
                    + "</pre>",
                ]
            )
        else:
            obj = json.loads((a.examples / "alignment" / (key + ".json")).read_text())
            lines = []
            for t in obj["turns"]:
                text = " ".join(obj["words"][i]["text"] for i in t["word_indices"])
                lines.append(
                    f"{t['start']:.2f}–{t['end']:.2f} s   ASR channel {t['channel']}   {text}"
                )
            events = ", ".join(
                f"{e['start']:.2f}–{e['end']:.2f} s" for e in obj["events"]
            )
            body.extend(
                [
                    "<h3>Base transcript and candidate bursts</h3>",
                    "<p>Channel numbers come from the base ASR. Speaker verification and performance captions are pending for this excerpt.</p>",
                    "<pre>" + escape("\n".join(lines)) + "</pre>",
                    "<p>Candidate bursts: " + escape(events or "none") + ".</p>",
                ]
            )
        if obj["warnings"]:
            body.append(
                "<p>Alignment diagnostics: "
                + escape(" · ".join(obj["warnings"]))
                + "</p>"
            )
        if prediction.is_file():
            body.append(
                "<details><summary>Turn-level verification evidence</summary><table><tr><th>Turn (s)</th><th>Label</th><th>Score</th><th>Clean crop (s)</th></tr>"
            )
            for t in obj["turns"]:
                s = t["speaker"]
                val = "—" if s["best_score"] is None else f"{s['best_score']:.3f}"
                crop = (
                    "—"
                    if s["verification_crop"] is None
                    else "–".join(f"{v:.2f}" for v in s["verification_crop"])
                )
                body.append(
                    f"<tr><td>{t['start']:.2f}–{t['end']:.2f}</td><td>{escape(s['label'])}</td><td>{val}</td><td>{crop}</td></tr>"
                )
            body.append("</table></details>")
        body.append("<details><summary>Listen to enrollment audio</summary>")
        for name, path in r["roster"].items():
            body.extend(
                ["<p>" + escape(name) + "</p>", player(a.examples / path, name)]
            )
        body.append(
            "</details><details><summary>Raw predictions, word times and events</summary><pre>"
            + escape(json.dumps(obj, ensure_ascii=False, indent=2))
            + "</pre></details></section>"
        )
        sections.append("".join(body))
        links.append(f'<a href="#{escape(key)}">{count} speakers</a>')
    html = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Universal Voice Annotation Pipeline · listening examples</title><style>
    body{margin:0 auto;padding:2rem max(1.2rem,4vw);max-width:62rem;background:#faf9f5;color:#182a36;font:17px/1.6 system-ui,sans-serif}h1{font-size:clamp(2rem,4vw,3.8rem);line-height:1.04;max-width:20ch}h2{font-size:1.8rem}section{border-top:3px solid #165362;margin-top:2rem;padding-top:1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55;background:white;padding:1rem;border:1px solid #c9d4d7;font:1rem/1.55 ui-monospace,monospace}audio{width:min(100%,36rem)}summary{cursor:pointer;color:#11596a}details{margin:1rem 0}table{border-collapse:collapse}th,td{border-bottom:1px solid #c8d3d4;text-align:left;padding:.4rem}nav{display:flex;gap:1.5rem;flex-wrap:wrap}a{color:#11596a}</style>
    <main><h1>Universal Voice Annotation Pipeline</h1><p>Listen to three continuous AMI meeting excerpts and inspect what the models heard. Participant counts come from manual annotations. The transcripts, names, anonymous labels, performance instructions and burst descriptions below are model predictions.</p><nav>"""
        + "".join(links)
        + "</nav>"
        + "".join(sections)
        + """<footer><p>Original recordings: AMI Consortium / University of Edinburgh. Continuous crops and MP3 listening encodes, CC BY 4.0. <a href="https://groups.inf.ed.ac.uk/ami/download/">Corpus and license</a> · <a href="https://github.com/LAION-AI/universal-voice-annotation-pipeline">Source code and reproduction</a>.</p></footer></main></html>"""
    )
    a.out.write_text(html)


if __name__ == "__main__":
    main()
