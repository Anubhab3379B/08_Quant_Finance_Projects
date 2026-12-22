"""Split build_all.py into two standalone repo directories."""
import shutil, os

BASE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE, 'build_all.py'), 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Helper functions: lines 0-42 (mc and save_nb definitions)
helper_lines = lines[0:43]

# NB1 cell definitions: lines 44-1252
nb1_lines = lines[44:1253]

# NB2 cell definitions: lines 1255-2643
nb2_lines = lines[1255:2644]

# --- PDE Option Pricing build.py ---
pde_header = '''\
"""
PDE Option Pricing -- Build Script
Generates pde_option_pricing.ipynb with all cells.
Run: python build.py
"""
import json, os

'''

# Extract mc and save_nb functions (skip the docstring header and BASE line)
funcs = []
in_func = False
for line in helper_lines:
    stripped = line.strip()
    if stripped.startswith('def ') or in_func:
        in_func = True
        funcs.append(line)
        # Reset when we hit a blank line after a function
    elif stripped.startswith('import json'):
        pass  # skip, we have our own
    elif stripped.startswith('BASE ='):
        pass  # skip
    elif stripped.startswith('"""') or stripped == '':
        pass

pde_content = pde_header
# Add the function defs from lines 17-42
for line in lines[17:43]:
    pde_content += line
pde_content += '\nBASE = os.path.dirname(os.path.abspath(__file__))\n\n'
for line in nb1_lines:
    pde_content += line

# Fix the save line
pde_content += '\nsave_nb(cells1, os.path.join(BASE, "pde_option_pricing.ipynb"))\n'
pde_content += '\nprint("Done! Notebook generated: pde_option_pricing.ipynb")\n'

with open(os.path.join(BASE, 'PDE_option_pricing', 'build.py'), 'w', encoding='utf-8') as f:
    f.write(pde_content)

# --- Portfolio Optimizer build.py ---
port_header = '''\
"""
Portfolio Optimization -- Build Script
Generates portfolio_optimization.ipynb with all cells.
Run: python build.py
"""
import json, os

'''

port_content = port_header
for line in lines[17:43]:
    port_content += line
port_content += '\nBASE = os.path.dirname(os.path.abspath(__file__))\n\n'
for line in nb2_lines:
    port_content += line

port_content += '\nsave_nb(cells2, os.path.join(BASE, "portfolio_optimization.ipynb"))\n'
port_content += '\nprint("Done! Notebook generated: portfolio_optimization.ipynb")\n'

with open(os.path.join(BASE, 'portfolio_optimizer', 'build.py'), 'w', encoding='utf-8') as f:
    f.write(port_content)

# Copy generated notebooks
shutil.copy(
    os.path.join(BASE, '01_pde_option_pricing.ipynb'),
    os.path.join(BASE, 'PDE_option_pricing', 'pde_option_pricing.ipynb')
)
shutil.copy(
    os.path.join(BASE, '02_portfolio_optimization.ipynb'),
    os.path.join(BASE, 'portfolio_optimizer', 'portfolio_optimization.ipynb')
)

print("Split complete!")
print(f"  PDE build.py: {len(pde_content):,} chars")
print(f"  Portfolio build.py: {len(port_content):,} chars")
