"""Remove the running header (template text) so the revised file matches the submitted file, which has none."""
import sys, zipfile, shutil, re
src, out = sys.argv[1], sys.argv[2]
tmp = out + ".tmp"
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
    for it in zi.infolist():
        d = zi.read(it.filename)
        if it.filename == "word/document.xml":
            s = d.decode("utf-8"); n = s.count("<w:headerReference")
            s = re.sub(r"<w:headerReference [^>]*/>", "", s); d = s.encode("utf-8"); print("header refs removed:", n)
        zo.writestr(it, d)
shutil.move(tmp, out)
