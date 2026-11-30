"""Render frozen V1/V2/V4 result figures using TikZ only.

The source manifest fixes all rows, order, arms, units and axes. This renderer
does not fit models, choose rows by result, calculate q values, or export data.
PDFs are vector assets for the IEEE manuscript; generated TeX is retained for
audit and edits. Dependencies: Python stdlib and pdfLaTeX/TikZ.
"""
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGS = ROOT / 'figures'
FIGS.mkdir(exist_ok=True)
MANIFEST = json.loads((ROOT / 'figure_selectors.json').read_text())
LEDGER = json.loads((ROOT / 'results/matched_comparison.json').read_text())

ARM_STYLE = {
    'DEVA_full': ('circle', 'Archived (full)'),
    'DEVA_matched': ('circle', 'Archived (matched)'),
    'independent_matched': ('square', 'Independent (matched)'),
}


def tex(s):
    return str(s).replace('&', r'\&').replace('_', r'\_').replace('%', r'\%')


def rows(spec_name, key='rows'):
    wanted = {r['screen_id'] for r in MANIFEST[spec_name][key]}
    selected = [r for r in LEDGER if r['screen_id'] in wanted]
    assert len(selected) == len(wanted)
    return {r['screen_id']: r for r in selected}


def ordered(spec_name, key='rows'):
    source = rows(spec_name, key)
    return [source[item['screen_id']] for item in MANIFEST[spec_name][key]]


def preamble(width, height, body):
    return r'''\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern,tikz}
\usepackage[paperwidth=''' + str(width) + r'''bp,paperheight=''' + str(height) + r'''bp,margin=0pt]{geometry}
\pagestyle{empty}\setlength{\parindent}{0pt}
\begin{document}\noindent
\begin{tikzpicture}[x=1bp,y=-1bp,remember picture,overlay,shift={(current page.north west)},every node/.style={inner sep=0pt}]
''' + body + r'''\end{tikzpicture}\mbox{}\end{document}
'''


def line(x1, y1, x2, y2, options=''):
    return rf'\draw[{options}] ({x1},{y1}) -- ({x2},{y2});'+'\n'


def text(x, y, value, size=10, anchor='center', bold=False):
    font = rf'\sffamily\fontsize{{{size}}}{{{size+2}}}\selectfont'
    if bold:
        font += r'\bfseries'
    return rf'\node[anchor={anchor},font={{{font}}}] at ({x},{y}) {{{tex(value)}}};'+'\n'


def point(x, y, arm):
    mark, _ = ARM_STYLE[arm]
    if mark == 'circle':
        return rf'\fill ({x},{y}) circle (2.7bp);'+'\n'
    return rf'\fill ({x-2.7},{y-2.7}) rectangle ({x+2.7},{y+2.7});'+'\n'


def axis_x(value, lo, hi, left, width):
    return left + (value - lo) / (hi - lo) * width


def horizontal_axis(left, top, width, height, lo, hi, ticks, title):
    y = top + height
    out = line(left, y, left + width, y, 'line width=.7pt')
    for tick in ticks:
        x = axis_x(tick, lo, hi, left, width)
        out += line(x, y, x, y + 4, 'line width=.6pt')
        label = f'{tick:g}'
        out += text(x, y + 14, label, 8)
    out += text(left + width/2, y + 31, title, 9)
    zero = axis_x(0, lo, hi, left, width)
    out += line(zero, top, zero, y, 'dashed,gray,line width=.6pt')
    return out


def legend(x, y, arms):
    out = ''
    for i, arm in enumerate(arms):
        xpos = x + i * 156
        out += point(xpos, y, arm)
        out += text(xpos + 8, y + 3, ARM_STYLE[arm][1], 8, 'west')
    return out


def render_v1():
    spec = MANIFEST['V1']; data = ordered('V1')
    width, height = 720, 314
    lefts = [76, 416]; panel_w, top, panel_h = 252, 56, 148
    body = text(40, 25, 'Adjusted proportion difference (later group minus earlier group)', 11, 'west', True)
    grouped = {m: [r for r in data if r['screen_key']['emotion_metric'] == m] for m in spec['metrics']}
    for m, left in zip(spec['metrics'], lefts):
        body += text(left + panel_w/2, 43, m, 10, 'center', True)
        body += horizontal_axis(left, top, panel_w, panel_h, *spec['x_limits'], [-40, -20, 0, 10], 'Percentage points')
        for index, row in enumerate(grouped[m]):
            k = row['screen_key']; label = f"{k['later_level']} minus {k['earlier_level']}"
            y = top + 29 + index * 48
            body += text(left - 10, y, label, 9, 'east')
            for arm, offset in zip(spec['arms'], [-6, 6]):
                v = row[arm]
                xlo = axis_x(100*v['ci95_low'], *spec['x_limits'], left, panel_w)
                xhi = axis_x(100*v['ci95_high'], *spec['x_limits'], left, panel_w)
                x = axis_x(100*v['difference_later_minus_earlier'], *spec['x_limits'], left, panel_w)
                body += line(xlo, y+offset, xhi, y+offset, 'line width=.75pt')
                body += line(xlo, y+offset-2, xlo, y+offset+2, 'line width=.7pt')
                body += line(xhi, y+offset-2, xhi, y+offset+2, 'line width=.7pt')
                body += point(x, y+offset, arm)
    body += legend(198, 268, spec['arms'])
    return width, height, body


def render_v2():
    spec = MANIFEST['V2']; data = ordered('V2')
    width, height = 720, 454
    lefts = [104, 424]; panel_w, top, panel_h = 228, 58, 304
    body = text(40, 25, 'Partial rank association with emotion proportion', 11, 'west', True)
    grouped = {m: [r for r in data if r['screen_key']['emotion_metric'] == m] for m in spec['metrics']}
    for m, left in zip(spec['metrics'], lefts):
        body += text(left + panel_w/2, 43, m, 10, 'center', True)
        body += horizontal_axis(left, top, panel_w, panel_h, *spec['x_limits'], [-.4, -.2, 0, .2], 'Partial rank correlation')
        by_feature = {r['screen_key']['change_feature']: r for r in grouped[m]}
        for index, feature in enumerate(spec['feature_order']):
            row = by_feature[feature]; y = top + 20 + index * 38
            if left == lefts[0]:
                body += text(left - 10, y, feature, 9, 'east')
            for arm, offset in zip(spec['arms'], [-5, 5]):
                v = row[arm]
                xlo = axis_x(v['partial_ci95_low'], *spec['x_limits'], left, panel_w)
                xhi = axis_x(v['partial_ci95_high'], *spec['x_limits'], left, panel_w)
                x = axis_x(v['rho_partial_comment_count'], *spec['x_limits'], left, panel_w)
                body += line(xlo, y+offset, xhi, y+offset, 'line width=.75pt')
                body += line(xlo, y+offset-2, xlo, y+offset+2, 'line width=.7pt')
                body += line(xhi, y+offset-2, xhi, y+offset+2, 'line width=.7pt')
                body += point(x, y+offset, arm)
    body += legend(214, 416, spec['arms'])
    return width, height, body


def render_v4():
    spec = MANIFEST['V4']; points = ordered('V4', 'point_rows'); intervals = ordered('V4', 'interval_rows')
    point_by_metric = {r['screen_key']['emotion_metric']: r for r in points}
    interval_by_key = {(r['screen_key']['emotion_metric'], r['screen_key']['method']): r for r in intervals}
    width, height = 720, 494
    lefts = [86, 318, 550]; panel_w, top, panel_h = 142, 72, 302
    body = text(40, 25, 'Primary completed-velocity association: working interval sensitivity', 11, 'west', True)
    for col, arm in enumerate(spec['arms']):
        left = lefts[col]
        body += text(left + panel_w/2, 45, ARM_STYLE[arm][1], 10, 'center', True)
        body += horizontal_axis(left, top, panel_w, panel_h, *spec['x_limits'], [-.6, -.3, 0, .3, .6], 'Spearman rho')
        for mi, metric in enumerate(spec['metrics']):
            base = top + 24 + mi * 154
            if col == 0:
                body += text(left - 12, base - 12, metric, 10, 'east', True)
            for si, scheme in enumerate(spec['method_order']):
                y = base + si * 16
                if col == 0:
                    label = 'iid' if scheme == 'iid' else scheme.replace('moving_block_', 'block ')
                    body += text(left - 12, y + 3, label, 8, 'east')
                row = interval_by_key[(metric, scheme)][arm]
                xlo = axis_x(row['ci95_low'], *spec['x_limits'], left, panel_w)
                xhi = axis_x(row['ci95_high'], *spec['x_limits'], left, panel_w)
                x = axis_x(point_by_metric[metric][arm]['rho'], *spec['x_limits'], left, panel_w)
                body += line(xlo, y, xhi, y, 'line width=.7pt')
                body += line(xlo, y-2, xlo, y+2, 'line width=.6pt')
                body += line(xhi, y-2, xhi, y+2, 'line width=.6pt')
                body += point(x, y, arm)
    body += text(360, 445, 'Same point within a panel; intervals vary by resampling scheme.', 8)
    return width, height, body


def write(name, renderer):
    width, height, body = renderer()
    tex_path = FIGS / f'{name}.tex'
    tex_path.write_text(preamble(width, height, body))
    with tempfile.TemporaryDirectory(prefix='emoiter-results-') as tmp:
        for _ in range(2):
            process = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error',
                                      f'-output-directory={tmp}', str(tex_path)], capture_output=True, text=True)
            if process.returncode:
                raise RuntimeError(process.stdout[-6000:])
        (FIGS / f'{name}.pdf').write_bytes((Path(tmp) / f'{name}.pdf').read_bytes())
    print(f'Built {name}.pdf from frozen source manifest')


if __name__ == '__main__':
    write('rq1_version_contrasts', render_v1)
    write('rq2_change_associations', render_v2)
    write('rq3_velocity_sensitivity', render_v4)
