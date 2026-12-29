"""
The tasks of the library that the server runs, in processes of their own
(see executor): fits, and preparations of data (see preparations, and
preparation_folders for where they write).

The runs of fits are known whoever started them (see known), by their
files (see files). They are started, stopped, resumed and deleted (see
control); one that is asked for twice is started once (see requests).
What is at work in a project keeps it from being moved or deleted (see
jobs).
Each says what it is (see models), its result (see details and results),
its progress, its log and its samples (see posteriors). What they are
made of are recipes (see recipes), which are compared (see
recipe_changes) and exported (see exports).
"""
