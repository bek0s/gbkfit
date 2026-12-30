"""
The tasks of the library that the server runs, each in a process of its
own (see executor). A request that arrives twice starts one task (see
requests). A project cannot be moved or deleted while a task uses it
(see jobs).

The preparations of data are in this package (see preparations, and
preparation_folders for the folders that they write in). The fits are in
gbkfit_server.runs.
"""
