"""
The palette of the Studio, a tool for its developers. In apps/studio,

    python -m palette

makes the themes (see themes) and writes them to
web/shared/design/themes.json, which the page reads (see palette.ts
there). It then audits them (see audit). The tests run the same audit on
the file, because it can also be edited by hand. The colours are
computed with ColorAide (see colours).
"""
