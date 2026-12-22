"""README.md の「プログラムの実行結果」の部分を、実行済みノートブックの出力で書き換える。

使い方（リポジトリのトップで）:
    python tools/update_outputs.py

README.md の中の
    <!-- output:ノートブック名 -->  …  <!-- /output -->
で囲まれた部分を、notebooks/ノートブック名.ipynb のテキスト出力（print の結果）で置き換える。
ノートブックを実行し直したら、このスクリプトを実行すれば README の出力も最新になる。
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"


def notebook_text(name):
    nb = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))
    parts = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for out in cell.get("outputs", []):
            if out["output_type"] == "stream" and out.get("name") == "stdout":
                parts.append("".join(out["text"]).rstrip())
            elif out["output_type"] == "error":
                parts.append(f"ERROR: {out['ename']}: {out['evalue']}")
    return "\n".join(p for p in parts if p)


def replace(match):
    name, folded = match.group(1), bool(match.group(2))
    body = f"```text\n{notebook_text(name)}\n```"
    if folded:
        body = (f"<details>\n<summary><code>notebooks/{name}.ipynb</code> の出力（全文、クリックで開く）</summary>\n\n"
                f"{body}\n\n</details>")
    return f"<!-- output:{name}{' folded' if folded else ''} -->\n{body}\n<!-- /output -->"


text = README.read_text(encoding="utf-8")
new, n = re.subn(r"<!-- output:(\w+)( folded)? -->.*?<!-- /output -->", replace, text, flags=re.S)
README.write_text(new, encoding="utf-8")
print(f"{n} か所の出力を更新しました")
