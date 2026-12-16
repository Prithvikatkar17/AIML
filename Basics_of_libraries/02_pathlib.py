from pathlib import Path


#Creating Paths

# Simple path
p = Path('folder/file.txt')

# Current directory
p = Path('.')

# Absolute path
p = Path('/home/prithviraj/projects')

# Home directory (~)
p = Path.home()
print(p)   # /home/prithviraj

# Current working directory
p = Path.cwd()
print(p)   # wherever your script is running from


#  Joining Paths with /

base = Path('projects')

# Join using / operator
full = base / 'ml_project' / 'data' / 'train.csv'
print(full)   # projects/ml_project/data/train.csv

# Path Properties

p = Path('/home/prithviraj/projects/train.py')

print(p.name)       # train.py          ← filename with extension
print(p.stem)       # train             ← filename without extension
print(p.suffix)     # .py               ← extension only
print(p.parent)     # /home/prithviraj/projects  ← parent folder
print(p.parts)      # ('/', 'home', 'prithviraj', 'projects', 'train.py')