"""Build a separate VS Code notebook without rewriting the executed QLoRA notebook."""
import json
from pathlib import Path


def build():
    nb = json.loads(Path("build/vscode.ipynb").read_text())
    cells = nb["cells"]
    if [c["id"] for c in cells] != ["fg-0", "stage", "fg-1", "fg-2", "fg-3", "fg-4"]:
        raise ValueError("Unexpected VS Code template")
    for cell in cells:
        cell["metadata"] = {}
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    cells[0]["source"] = ["""# FinGuard · Standalone LoRA vs completed QLoRA
Use a fresh Kaggle T4 kernel from VS Code with Internet. This private notebook runs only unquantized LoRA, starting from the original Llama checkpoint. It compares against saved QLoRA metrics after verifying the split and model. Use the hidden token prompt.

Keep REQUIRE_RESUME false for a first run. Download the LoRA checkpoint periodically. After evaluation save finguard-lora.zip and comparison.json from /kaggle/working. The ZIP also contains the comparison.
"""]
    cells[1]["metadata"] = {"jupyter": {"source_hidden": True}}
    setup = "".join(cells[2]["source"])
    if 'MODE = "qlora"' not in setup:
        raise ValueError("Missing model selector")
    setup = setup.replace('MODE = "qlora"  # choose "lora" for a separate run', 'MODE = "lora"')
    setup += '\nassert MODE == "lora"\n'
    for file in ("reports/qlora.json", "compare_runs.py", "adapters.py"):
        setup += f"Path({file!r}).write_text({Path(file).read_text()!r})\n"
    cells[2]["source"] = setup.splitlines(True)
    final = "".join(cells[5]["source"]) + '''
comparison = output / "comparison.json"
run("compare_runs.py", str(archive), "--out", str(comparison))
with zipfile.ZipFile(archive, "a", zipfile.ZIP_DEFLATED) as z:
    z.write(comparison, "reports/comparison.json")
    z.write("reports/qlora.json")
'''
    cells[5]["source"] = final.splitlines(True)
    Path("build/lora.ipynb").write_text(json.dumps(nb, indent=1))


if __name__ == "__main__":
    build()
