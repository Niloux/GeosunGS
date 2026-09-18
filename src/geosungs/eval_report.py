"""Offline evaluation gallery: no server or external assets required."""

import html
import json
from pathlib import Path
from urllib.parse import quote


def write_report(directory, summary, rows):
    template = Path(__file__).with_name("eval_report.html").read_text(encoding="utf-8")
    data = json.dumps({"summary": summary, "images": rows}, ensure_ascii=False)
    # The payload is inert JSON, including for names containing HTML delimiters.
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    (directory / "index.html").write_text(
        template.replace(
            "__INDEX_LINK__", "../../index.html" if directory.name == "train" else "../index.html"
        ).replace("__REPORT_DATA__", data),
        encoding="utf-8",
    )


def write_report_index(directory):
    entries = []
    for path in sorted(directory.glob("*/metrics.json"), reverse=True):
        saved = json.loads(path.read_text(encoding="utf-8"))["summary"]
        step_dir = path.parent
        for folder in (step_dir, step_dir / "train"):
            if not (folder / "index.html").is_file():
                continue
            split = "train" if folder.name == "train" else saved["split"]
            target = quote((folder / "index.html").relative_to(directory).as_posix())
            entries.append(
                f'<li><a href="{target}">Step {saved["step"]} · {html.escape(split)}</a></li>'
            )
    (directory / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>评估记录</title>'
        "<style>body{font:18px system-ui;background:#111827;color:#eee;max-width:900px;"
        "margin:60px auto;padding:20px}a{color:#8acfff}li{padding:14px}</style>"
        "<h1>评估记录</h1><p>选择步数，查看分组图像对比与指标。</p><ul>"
        + "".join(entries)
        + "</ul></html>",
        encoding="utf-8",
    )
