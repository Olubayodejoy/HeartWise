"""Execute generated notebooks and retain real text and plot outputs."""
from pathlib import Path
import base64
import contextlib
import io
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT.parent)
for path in sorted(ROOT.glob('*_evaluation.ipynb')):
    notebook = json.loads(path.read_text())
    namespace = {'__name__': '__main__'}
    count = 0
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        count += 1
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(''.join(cell['source']), str(path), 'exec'), namespace)
        outputs = []
        if buffer.getvalue():
            outputs.append({'output_type':'stream','name':'stdout','text':buffer.getvalue().splitlines(keepends=True)})
        for n in plt.get_fignums():
            fig = plt.figure(n)
            img = io.BytesIO()
            fig.savefig(img, format='png', bbox_inches='tight')
            outputs.append({'output_type':'display_data','data':{'image/png':base64.b64encode(img.getvalue()).decode()},'metadata':{}})
        plt.close('all')
        cell['execution_count'] = count
        cell['outputs'] = outputs
    path.write_text(json.dumps(notebook, indent=2), encoding='utf-8')
    print('Executed', path.name)
