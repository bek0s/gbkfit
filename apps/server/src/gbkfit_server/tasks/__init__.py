"""
The tasks of the library that the server runs, in processes of their own
(see executor): one that is asked for twice is started once (see
requests), and what is at work in a project keeps it from being moved or
deleted (see jobs).

The preparations of data are here (see preparations, and
preparation_folders for where they write); the fits are in
gbkfit_server.runs.
"""
