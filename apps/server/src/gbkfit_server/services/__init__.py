"""
The services of the server, in plain Python (the API serves them;
see gbkfit_server.api): the workspace and its projects and runs, the
jobs and their executors, the renders and their workers, and the events.
Nothing is imported here: a worker imports the modules it needs
(see render_worker).
"""
