
import json
import os
import re

notebook_path = r"D:\I5\EDA\Adult\EDA\EDA_part.ipynb"
with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

code_cells = [c['source'] for c in nb['cells'] if c['cell_type'] == 'code']

full_code = ""
for cell in code_cells:
    cell_code = "".join(cell)
    full_code += cell_code + "\n\n"

# Replace the data path
full_code = full_code.replace('/content/adult_cleaned.csv', r'D:\I5\EDA\Adult\Clean\adult_cleaned.csv')

# Add imports if missing (sometimes they are in different cells)
header = """
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from scipy.stats import chi2_contingency
import os

# Create output directory
output_dir = r"D:\I5\EDA\Adult\EDA\eda-image"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Set plotly renderer to generate static images if needed, but we will use write_image
import plotly.io as pio
pio.templates.default = "plotly_white"

"""

# We need to systematically replace plot showing with plot saving.
# This is tricky with regex, so we'll append a "save" function wrapper or search/replace specific patterns.

# Pattern 1: fig.show() -> fig.write_image(...)
# We need to give them unique names.
lines = full_code.split('\n')
new_lines = []
plot_counter = 1

for line in lines:
    if 'pd.read_csv' in line:
        # already handled by direct replace above, but let's ensure path consistency if variable naming differs
        pass 
    
    if 'fig.show()' in line:
        indent = line[:line.find('fig.show()')]
        new_line = f'{indent}fig.write_image(f"{{output_dir}}/plot_{plot_counter}.png", width=1200, height=800)\n{indent}print(f"Saved plot_{plot_counter}.png")'
        # new_lines.append(line) # Keep the show? No, we are running as script.
        new_lines.append(new_line)
        plot_counter += 1
    elif 'plt.show()' in line:
        indent = line[:line.find('plt.show()')]
        new_line = f'{indent}plt.savefig(f"{{output_dir}}/plot_{plot_counter}.png", bbox_inches="tight")\n{indent}plt.close()\n{indent}print(f"Saved plot_{plot_counter}.png")'
        new_lines.append(new_line)
        plot_counter += 1
    else:
        new_lines.append(line)

script_content = header + "\n".join(new_lines)

with open(r"D:\I5\EDA\Adult\EDA\run_eda_export.py", 'w', encoding='utf-8') as f:
    f.write(script_content)

print("Script extracted and modified.")
