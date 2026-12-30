"""
The views of cubes, and the pictures of datasets, of the responses of
instruments and of lenses.

A client asks for views of cubes (see requests). The cubes come from a
data file or a dataset (see sources), or from a model (see
evaluation.evaluated). They are kept for later views (see cube_store). A
view is cut from the cubes (see cut), with measurements such as moments
(see measures). Its answer has a header and arrays (see answers).

The other pictures need no cubes: small pictures of datasets (see
thumbnails), PSFs and LSFs (see instruments), and lenses (see lenses).
"""
