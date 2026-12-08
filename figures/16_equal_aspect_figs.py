"""
Paper image format (equal aspect, depth exaggeration, one colour bar per image), imported by
17_paper_born_figs_120_130.py as OVERRIDE.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT16 = os.path.join(HERE, '16_equal_aspect_figs')
os.makedirs(OUT16, exist_ok=True)

# -- equal-aspect replacements, injected after the definitions of each script --------------------------------------
OVERRIDE = r'''
EQ_W = 3.6                                   # axes width (in); height follows the physical aspect ratio
Z_EXAG = 1.25                                # user 2026-11-24: depth slightly enlarged (vertical exaggeration 1.25)
EQ_ML, EQ_MT, EQ_MB, EQ_GAP, EQ_CBW = 0.62, 0.62, 0.10, 0.08, 0.12


def _eq_canvas(ext, mr):
    xr, zr = abs(ext[1] - ext[0]), abs(ext[2] - ext[3])
    w = EQ_W
    h = w * zr / xr * Z_EXAG
    fw, fh = EQ_ML + w + EQ_GAP + EQ_CBW + mr, EQ_MT + h + EQ_MB
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes((EQ_ML / fw, EQ_MB / fh, w / fw, h / fh))
    cax = fig.add_axes(((EQ_ML + w + EQ_GAP) / fw, EQ_MB / fh, EQ_CBW / fw, 0.75 * h / fh))
    return fig, ax, cax


def image(a, ext, name, size=None, label='', cmap='gray', interp=None, arrow=None, xl=XL, yl=ZL, nx=None,
          aspect='equal', pct=99.5, clip=None):
    """equal-aspect image: same clip rule and colour bar as before"""
    clip = float(np.percentile(np.abs(a), pct)) if clip is None else clip
    fig, ax, cax = _eq_canvas(ext, 0.45)
    im = ax.imshow(a, cmap=cmap, vmin=-clip, vmax=clip, extent=ext, aspect=Z_EXAG, interpolation=interp or INTERP)
    top_axis(ax, xl, yl, nx)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    for tip, tail in ([] if arrow is None else arrow):
        ax.annotate('', xy=tip, xytext=tail, arrowprops=dict(arrowstyle='-|>', color='red', lw=2.0, mutation_scale=16))
    colorbar_mag(fig, im, cax, label, label_top=True)
    save(fig, name)
    return clip


def model_image(a, ext, name, label, interp, lo=None, hi=None):
    """equal-aspect true model: cmap seismic, own range, colour bar with x 10^n above and the label on its right"""
    fig, ax, cax = _eq_canvas(ext, 0.75)
    im = ax.imshow(a, cmap='seismic', vmin=float(a.min()) if lo is None else lo, vmax=float(a.max()) if hi is None else hi,
                   extent=ext, aspect=Z_EXAG, interpolation=interp)
    top_axis(ax, XL, ZL)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    colorbar_mag(fig, im, cax, label)
    save(fig, name)
'''


def run(script, out_old, marker, args=(), after=False):
    """execute <script> with the output folder moved to 16_equal_aspect_figs/<out_old> and OVERRIDE inserted before
    (or after, after=True) the first occurrence of <marker>"""
    src = open(os.path.join(HERE, script)).read()
    new_out = repr(os.path.join(OUT16, out_old))
    src = src.replace(f"os.path.join(HERE, '{out_old}')", new_out)
    src = src.replace("os.path.join(HERE, f'14_paper_born_figs_BP110_it{IT}')",
                      f"os.path.join({repr(OUT16)}, f'14_paper_born_figs_BP110_it{{IT}}')")
    i = src.index(marker)
    if after:
        i = src.index('\n', i) + 1
    src = src[:i] + OVERRIDE + '\n' + src[i:]
    sys.argv = [script] + list(args)
    g = {'__file__': os.path.join(HERE, script), '__name__': '__main__'}
    t0 = time.time()
    exec(compile(src, script, 'exec'), g)
    print(f'{script}: done in {time.time() - t0:.1f} s -> {eval(new_out) if "14_" not in script else OUT16}')


if __name__ == '__main__':
    run('10_paper_born_figs.py', '10_paper_born_figs', "for M in ('L', 'BP'):")
    run('11_paper_born_figs_it80.py', '11_paper_born_figs_it80', "for M in ('L', 'BP'):")
    run('14_paper_born_figs_BP110.py', '14_paper_born_figs_BP110_it160', 'log(f"\\n=== 14_paper_born_figs_BP110',
        args=('run=nyq2_it160',))
    # 15 builds its definitions from 11 with exec(); the override goes after that exec and uses its own OUT
    src15 = open(os.path.join(HERE, '15_bp110_it160_N1_clip.py')).read()
    src15 = src15.replace("os.path.join(HERE, '15_bp110_it160_N1_clip')", repr(os.path.join(OUT16, '15_bp110_it160_N1_clip')))
    j = src15.index("exec(compile(src, '11_defs', 'exec'))")
    j = src15.index('\n', j) + 1
    src15 = src15[:j] + 'os.makedirs(OUT, exist_ok=True)\nLOG = os.path.join(OUT, "log.txt")\n' + OVERRIDE + '\n' + src15[j:]
    sys.argv = ['15_bp110_it160_N1_clip.py']
    exec(compile(src15, '15_bp110_it160_N1_clip.py', 'exec'),
         {'__file__': os.path.join(HERE, '15_bp110_it160_N1_clip.py'), '__name__': '__main__'})
    print('15_bp110_it160_N1_clip.py: done')
