# Write the Kaggle kernel folders (test / main) from the template and the input blob.
import json, os, sys
HERE = "<research repo>/runs/realenv_v6c_checks/"
tpl = open(HERE + "work/v6c_checks_template.py").read(); blob = open(HERE + "work/inputs.b64").read()
for mode, slug in (("test", "v6c-checks-test"), ("main", "v6c-checks-main")):
    d = HERE + f"kaggle_{mode}/"; os.makedirs(d, exist_ok=True)
    code = tpl.replace("__MODE__", mode).replace("__BLOB__", blob)
    fn = slug.replace("-", "_") + ".py"
    open(d + fn, "w").write(code)
    json.dump({"id": f"skipidypop/{slug}", "title": slug, "code_file": fn, "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
               "kernel_sources": []}, open(d + "kernel-metadata.json", "w"))
    print(d + fn, len(code))
