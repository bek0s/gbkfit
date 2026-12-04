"""
The version of the format of configurations.
"""

__all__ = [
    'FORMAT_VERSION'
]


# The version of the format of configurations, which configuration files
# (their section 'version') and projects (their marker) carry. A change
# of the format raises it by one, with the rules that rewrite the
# configurations of the version before.
FORMAT_VERSION = 31
