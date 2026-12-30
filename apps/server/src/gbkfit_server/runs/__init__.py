"""
The runs of fits.

The server follows the runs of a project, whoever started them (see
known), by reading their files (see files). Clients start, stop, resume
and delete runs through control.

The other modules hold what clients read of a run: its state (see
models), its recipe and its result (see details and results), its
progress, its log, and the samples of its posterior (see posteriors).
"""
