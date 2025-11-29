#!/usr/bin/env python3
"""
Wrapper script to run preprocessing with proper Python path handling
"""
import sys
import os

# Remove system dist-packages to avoid NumPy conflicts
sys_paths_to_remove = [p for p in sys.path if 'dist-packages' in p]
for p in sys_paths_to_remove:
    sys.path.remove(p)

# Ensure user site-packages is first
user_site = os.path.expanduser('~/.local/lib/python3.12/site-packages')
if user_site in sys.path:
    sys.path.remove(user_site)
sys.path.insert(0, user_site)

# Now run preprocessing
exec(open('preprocessing.py').read())
