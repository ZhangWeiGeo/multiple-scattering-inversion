"""Schematic of the six gradient terms of third-order truncated Born inversion.
Panels a-c (second-order terms, two anomalies) are the original figures
original_figure1[abc].tex (the same as ../schematic/figure1[abc].tex), compiled unchanged.
Panels d-f (the three extra third-order terms) use three anomalies:
Three velocity anomalies B1 (left), B2 (middle, deeper, gradient point x'), B3 (right).
Forward wavefields U_p: dashed; adjoint wavefields V_q: solid.
Writes schematic_<a..f>.tex and compiles them with pdflatex.
Based on ../schematic/figure1[abc].tex."""
import subprocess, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

head = r"""\documentclass[tikz,border=2pt]{standalone}
\usepackage{tikz}
\usetikzlibrary{shapes.geometric}
\begin{document}
\begin{tikzpicture}[
    >=stealth, line width=0.9pt,
    surf/.style={draw=black, line width=1.1pt},
    body/.style={ellipse, minimum width=1.3cm, minimum height=0.95cm, fill=gray!35, draw=black!70},
    img/.style={ellipse, minimum width=1.3cm, minimum height=0.95cm, fill=gray!75, draw=black},
    fw/.style={draw=black, dashed, ->, shorten >=1pt},
    ad/.style={draw=black, ->, shorten >=1pt},
    lab/.style={font=\small\bfseries, text=black},
    raylab/.style={font=\small, fill=white, inner sep=1pt}
]
\draw[surf] (0,4) -- (6,4);
\coordinate (S) at (1.7,4);
\coordinate (R) at (4.3,4);
\node[lab, above] at (S) {$\mathbf{x}_s$};
\node[lab, above] at (R) {$\mathbf{x}_r$};
"""
tail = "\\end{tikzpicture}\n\\end{document}\n"

# (style, from, to, label, label position along the path)
panels = {
 # same four segments as panel e (S-B1, B1-B2, R-B3, B3-B2); only labels and directions change
 'd': ('B3', [('fw','S','B1','U_0'), ('fw','B1','B2','U_1'), ('fw','B2','B3','U_2'), ('ad','R','B3','V_0')]),
 'e': ('B2', [('fw','S','B1','U_0'), ('fw','B1','B2','U_1'), ('ad','R','B3','V_0'), ('ad','B3','B2','V_1')]),
 'f': ('B1', [('fw','S','B1','U_0'), ('ad','R','B3','V_0'), ('ad','B3','B2','V_1'), ('ad','B2','B1','V_2')]),
}
for k, (im, rays) in panels.items():
    body = ''
    for b, xy in (('B1', '(0.9,2.3)'), ('B2', '(3.0,0.9)'), ('B3', '(5.1,2.3)')):
        body += (f"\\node[img] ({b}) at {xy} {{$\\mathbf{{x}}'$}};\n" if b == im
                 else f"\\node[body] ({b}) at {xy} {{}};\n")
    for st, a, b, lab in rays:
        # labels of rays from the surface sit outside the ray, scattered rays sit above
        side = 'left' if (a == 'S' and b != 'B2') or a == 'B1' else 'right'
        if a == 'R' and b == 'B3': side = 'right'
        if a == 'S' and b == 'B1': side = 'left'
        if a == 'S' and b == 'B2': side = 'left'
        if a == 'R' and b == 'B2': side = 'right'
        if a in ('B1', 'B3') and b in ('B1', 'B3'): side = 'above'
        if a == 'B3' and b == 'B2': side = 'right'
        if a == 'B1' and b == 'B2': side = 'left'
        if a == 'B2' and b == 'B1': side = 'left'
        if a == 'B2' and b == 'B3': side = 'right'
        body += (f"\\draw[{st}] ({a}) -- node[raylab, {side}=2pt, pos={0.3 if a in ('S','R') else 0.5}] "
                 f"{{$\\mathbf{{{lab[0]}}}_{lab[2]}$}} ({b});\n")
    open(f'schematic_{k}.tex', 'w').write(head + body + tail)
    subprocess.run(['pdflatex', '-interaction=nonstopmode', f'schematic_{k}.tex'],
                   stdout=subprocess.DEVNULL, check=True)
    subprocess.run(['pdftoppm', '-png', '-r', '100', '-singlefile', f'schematic_{k}.pdf', f'schematic_{k}'], check=True)
for k in 'abc':
    subprocess.run(['pdflatex', '-interaction=nonstopmode', f'original_figure1{k}.tex'],
                   stdout=subprocess.DEVNULL, check=True)
    os.replace(f'original_figure1{k}.pdf', f'schematic_{k}.pdf')
    subprocess.run(['pdftoppm', '-png', '-r', '100', '-singlefile', f'schematic_{k}.pdf', f'schematic_{k}'], check=True)
print('done')
