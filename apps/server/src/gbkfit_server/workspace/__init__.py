"""
The folder that the server serves: its projects, their pieces, data
files and runs.

Everything that writes in a project does so in Workspace.writing. This
allows one write at a time, and tells the clients about it (see
changes).
"""
