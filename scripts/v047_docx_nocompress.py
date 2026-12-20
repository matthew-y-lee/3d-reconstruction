"""v047: mark a .docx so Word keeps its pictures at full resolution (w:doNotAutoCompressPictures in settings.xml).
    python v047_docx_nocompress.py file.docx
"""
import shutil
import sys
import zipfile

f = sys.argv[1]
tmp = f + '.tmp'
with zipfile.ZipFile(f) as zi, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zo:
    for it in zi.infolist():
        data = zi.read(it.filename)
        if it.filename == 'word/settings.xml':
            x = data.decode('utf-8')
            if 'doNotAutoCompressPictures' not in x:
                # CT_Settings order: ... compat, docVars, rsids, mathPr, attachedSchema, themeFontLang,
                # clrSchemeMapping, doNotIncludeSubdocsInStats, doNotAutoCompressPictures, forceUpgrade, ...
                later = ('<w:forceUpgrade', '<w:captions', '<w:readModeInkLockDown', '<w:smartTagType',
                         '<w:schemaLibrary', '<w:shapeDefaults', '<w:doNotEmbedSmartTags', '<w:decimalSymbol',
                         '<w:listSeparator', '</w:settings>')
                i = min(x.index(t) for t in later if t in x)
                x = x[:i] + '<w:doNotAutoCompressPictures/>' + x[i:]
            data = x.encode('utf-8')
        zo.writestr(it, data)
shutil.move(tmp, f)
print('no picture compression:', f)
