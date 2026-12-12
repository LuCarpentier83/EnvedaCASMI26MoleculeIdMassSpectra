"""Copy a 0.532-family notebook and patch its 12-architecture ranks 2-25 fusion cell (neon17).

Options:
  --rank1          let the 12-model fusion reorder rank 1 too (KEEP1 lock and its asserts removed)
  --lib-shield X   NEON17_LIB_SHIELD_TAU (lists with a library match >= X are left alone; default 0.80)
  --w-log X        NEON17_W_LOG (weight of the fused score against the rank prior; default 0.31)
"""
import argparse
import json
from pathlib import Path


def sub(src, old, new, what):
    assert src.count(old) == 1, f"{what}: found {src.count(old)} times"
    return src.replace(old, new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_dir")
    ap.add_argument("out_dir")
    ap.add_argument("slug")
    ap.add_argument("title")
    ap.add_argument("--rank1", action="store_true")
    ap.add_argument("--lib-shield", type=float)
    ap.add_argument("--w-log", type=float)
    a = ap.parse_args()

    base = Path(a.base_dir)
    meta = json.loads((base / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((base / meta["code_file"]).read_text(encoding="utf-8"))

    cells = [c for c in nb["cells"] if c["cell_type"] == "code" and "NEON17_ON = True" in "".join(c["source"])]
    assert len(cells) == 1, len(cells)
    cell = cells[0]
    src = "".join(cell["source"])

    if a.rank1:
        src = sub(src, 'order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])',
                  'order = np.argsort(-sc, kind="stable")', "order")
        src = sub(src, 'assert int(order[0]) == 0, "KEEP1 violation!"', "pass", "assert order")
        src = sub(src, 'assert reordered[0] == top25[0], "KEEP1 SMILES violation!"', "pass", "assert smiles")
        src = sub(src, 'assert a.split(";")[0] == b.split(";")[0], "Rank-1 changed under KEEP1!"', "pass", "assert csv")
        src = sub(src, 'assert _st_aud.get("r1_moved", -1) == 0, f"KEEP1 violation: {_st_aud}"', "pass", "assert selftest")
        print("neon17 | rank 1 unlocked")
    if a.lib_shield is not None:
        src = sub(src, "NEON17_LIB_SHIELD_TAU = 0.80\n", f"NEON17_LIB_SHIELD_TAU = {a.lib_shield}\n", "lib shield")
        print(f"neon17 | lib shield {a.lib_shield}")
    if a.w_log is not None:
        src = sub(src, "NEON17_W_LOG = 0.31\n", f"NEON17_W_LOG = {a.w_log}\n", "w_log")
        print(f"neon17 | w_log {a.w_log}")

    cell["source"] = src.splitlines(keepends=True)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    code_file = a.slug + ".ipynb"
    (out / code_file).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta.update(id="lucarpentier83/" + a.slug, title=a.title, code_file=code_file, is_private=True)
    meta.pop("id_no", None)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
