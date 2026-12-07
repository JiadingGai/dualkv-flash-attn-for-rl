#!/usr/bin/env python3
"""DualKV poster, alternate layout inspired by the official FA3 poster.

Vector PDF at 140 x 90 cm. All prose, diagrams, and data are DualKV's;
the reference supplies the open three-column layout and visual styling.
"""
import argparse
import json
import math
import os
from pathlib import Path

from reportlab.graphics import renderPDF
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', type=Path, default=ROOT.parents[1] / 'outputs' / 'fa3-style')
args = parser.parse_args()
OUT = args.output_dir.resolve()
OUT.mkdir(parents=True, exist_ok=True)

FONT_CANDIDATES = [
    Path(os.environ.get('DUALKV_FONT_DIR', '/nonexistent')),
    Path('/Users/jiadinggai/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/libreoffice-headless/libreoffice/LibreOfficeDev.app/Contents/Resources/fonts/truetype'),
    Path('/usr/share/fonts/truetype/dejavu'),
]
font_dir = next((p for p in FONT_CANDIDATES if (p / 'DejaVuSans.ttf').exists()), None)
if font_dir is None:
    raise RuntimeError('Set DUALKV_FONT_DIR to a directory containing DejaVu Sans fonts.')
for name, filename in [('Body', 'DejaVuSans.ttf'), ('Bold', 'DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
pdfmetrics.registerFontFamily('Body', normal='Body', bold='Bold', italic='Body', boldItalic='Bold')

W, H = 2100, 1350
CM = 72 / 2.54
SCALE = 140 * CM / W
BLACK = '#111111'
MUTED = '#455761'
RED = '#C82326'
PALE_BLUE = '#DFEDF8'
BLUE = '#327BA0'
PROMPT = '#D9EAF3'
RESP = ['#F2D3C9', '#E0E9CF', '#E0D8ED']
PURPLE = '#8964AD'
ORANGE = '#E29245'
GREEN = '#4C947B'
GRID = '#DEE3E6'
PAPER = 'https://arxiv.org/abs/2605.15422'
FA2_CODE = 'https://github.com/amazon-science/dualkv-flash-attn-for-rl'
FA3_CODE = 'https://github.com/JiadingGai/dualkv-flash-attn-for-rl/tree/fa3_devel'
REFERENCE = 'https://neurips.cc/media/PosterPDFs/NeurIPS%202024/93328.png?t=1733852252.1040823'

KERNEL = [
    {'P': 4096, 'N': 28, 'speedup': 1.21, 'memory_reduction_percent': 36},
    {'P': 16384, 'N': 28, 'speedup': 3.49, 'memory_reduction_percent': 72},
    {'P': 32768, 'N': 16, 'speedup': 5.30, 'memory_reduction_percent': 77},
    {'P': 32768, 'N': 28, 'speedup': 6.00, 'memory_reduction_percent': 78},
    {'P': 65536, 'N': 16, 'speedup': 7.82, 'memory_reduction_percent': 81},
]
TRAINING = [
    {'name': '8B GRPO', 'label': ['GRPO', 'mb4'], 'update': 1.63, 'step': 1.48,
     'scope': '8 H100; both mb4'},
    {'name': '8B GRPO', 'label': ['GRPO', 'mb8'], 'update': 2.09, 'step': 1.66,
     'scope': '8 H100; DualKV mb8, FA2 mb4'},
    {'name': '8B DAPO', 'label': ['DAPO', 'mb8'], 'update': 2.47, 'step': 1.82,
     'scope': '8 H100; DualKV mb8, FA2 mb4'},
    {'name': '30B MoE GRPO', 'label': ['MoE', 'mb8'], 'update': 3.82, 'step': 3.38,
     'scope': '16 H100; both mb8; DualKV SP1, FA2 SP4'},
]

PDF = OUT / 'dualkv-neurips2026-poster-fa3-style.pdf'
c = canvas.Canvas(str(PDF), pagesize=(140 * CM, 90 * CM), pageCompression=1)
c.setTitle('DualKV: Shared-Prompt Flash Attention for Efficient RL Training with Large Rollouts and Long Contexts')
c.setAuthor('Jiading Gai, Shuai Zhang, Xiang Song, Bernie Wang, George Karypis')
c.setSubject('NeurIPS 2026 poster; alternate FA3-inspired layout; camera-ready results.')
c.scale(SCALE, SCALE)
COPY = []
TEXT_BOXES = []


def color(value):
    return HexColor(value)


def rect(x, y, w, h, fill, stroke=None, lw=0.8):
    assert 0 <= x and 0 <= y and x + w <= W + .01 and y + h <= H + .01
    c.setFillColor(color(fill))
    if stroke:
        c.setStrokeColor(color(stroke))
    c.setLineWidth(lw)
    c.rect(x, H-y-h, w, h, fill=1, stroke=bool(stroke))


def line(x1, y1, x2, y2, col=BLACK, lw=1.0, dash=None):
    c.saveState()
    c.setStrokeColor(color(col))
    c.setLineWidth(lw)
    if dash:
        c.setDash(dash)
    c.line(x1, H-y1, x2, H-y2)
    c.restoreState()


def arrow(x1, y1, x2, y2, col=BLACK, lw=1.2, head=6):
    line(x1, y1, x2, y2, col, lw)
    theta = math.atan2(y2-y1, x2-x1)
    pts = [(x2, y2), (x2-head*math.cos(theta-.45), y2-head*math.sin(theta-.45)),
           (x2-head*math.cos(theta+.45), y2-head*math.sin(theta+.45))]
    p = c.beginPath()
    p.moveTo(pts[0][0], H-pts[0][1])
    for x, y in pts[1:]:
        p.lineTo(x, H-y)
    p.close()
    c.setFillColor(color(col))
    c.drawPath(p, fill=1, stroke=0)


def text(s, x, y, size=20, bold=False, col=BLACK, align='left', max_width=None):
    font = 'Bold' if bold else 'Body'
    width = pdfmetrics.stringWidth(s, font, size)
    if max_width is not None:
        assert width <= max_width + .1, (s, width, max_width)
    left = x if align == 'left' else x-width/2 if align == 'center' else x-width
    assert left >= -.1 and left+width <= W+.1 and y+size <= H+.1, (s, left, width, y)
    c.setFillColor(color(col))
    c.setFont(font, size)
    c.drawString(left, H-y-size*.80, s)
    COPY.append(s)
    TEXT_BOXES.append({'text': s, 'box': [left, y, width, size]})


def para(s, x, y, w, size=20, leading=27, max_h=150, col=BLACK):
    p = Paragraph(s, ParagraphStyle('body', fontName='Body', fontSize=size,
                  leading=leading, textColor=color(col), spaceAfter=0))
    _, ph = p.wrap(w, max_h)
    assert ph <= max_h+.1, (s, ph, max_h)
    assert y+ph <= H
    p.drawOn(c, x, H-y-ph)
    COPY.append(s)
    TEXT_BOXES.append({'text': s, 'box': [x, y, w, ph]})
    return y+ph


def heading(s, x, y, w, size=26):
    text(s, x+w/2, y, size, True, align='center', max_width=w)


def node(s, x, y, w, h, fill=PROMPT, size=18, bold=False):
    rect(x, y, w, h, fill, '#4C555B', .8)
    lines = s.split('\n')
    top = y+(h-len(lines)*(size+3))/2+2
    for i, content in enumerate(lines):
        text(content, x+w/2, top+i*(size+3), size, bold, align='center', max_width=w-12)


def callout(s, x, y, w, h, size=20, leading=27):
    rect(x, y, w, h, PALE_BLUE)
    para(s, x+14, y+12, w-28, size, leading, h-24, MUTED)


def red(s):
    return f'<font color="{RED}">{s}</font>'


def qr(url, x, y, size):
    widget = QrCodeWidget(url, barLevel='M', barBorder=4)
    x0, y0, x1, y1 = widget.getBounds()
    factor = size/(x1-x0)
    d = Drawing(size, size, transform=[factor, 0, 0, factor, 0, 0])
    d.add(widget)
    renderPDF.draw(d, c, x, H-y-size)
    c.linkURL(url, (x, H-y-size, x+size, H-y), relative=1, thickness=0)


def chart(x, y, w, title, values, labels, ymax, ticks, bar_color, value_fmt, unit='', baseline=None):
    heading(title, x, y, w, 18)
    gx, gy, gw, gh = x+36, y+45, w-48, 148
    for tick in ticks:
        yy = gy+gh-tick/ymax*gh
        line(gx, yy, gx+gw, yy, GRID, .7)
        text(f'{tick}{unit}', gx-7, yy-6, 12.5, col=MUTED, align='right')
    if baseline is not None:
        yy = gy+gh-baseline/ymax*gh
        line(gx, yy, gx+gw, yy, '#888888', .8, [3, 3])
    line(gx, gy, gx, gy+gh, BLACK, .9)
    line(gx, gy+gh, gx+gw, gy+gh, BLACK, .9)
    step = gw/len(values)
    bw = min(36, step*.64)
    for i, (value, label) in enumerate(zip(values, labels)):
        cx = gx+(i+.5)*step
        bh = value/ymax*gh
        rect(cx-bw/2, gy+gh-bh, bw, bh, bar_color)
        text(value_fmt(value), cx, gy+gh-bh-18, 13.5, True, align='center')
        for j, row in enumerate(label):
            text(row, cx, gy+gh+10+j*16, 12.5, align='center', max_width=step+3)


# Unboxed, centered header follows the FA3 reference.
title = 'DualKV: Shared-Prompt Flash Attention for Efficient RL Training with Large Rollouts and Long Contexts'
text(title, W/2, 37, 36, align='center', max_width=W-90)
text('Jiading Gai¹*†   Shuai Zhang²*   Xiang Song³†   Bernie Wang⁴†   George Karypis⁴˒⁵†',
     W/2, 108, 24, align='center', max_width=W-100)
text('¹ Siemens     ² Amazon Web Services     ³ Google     ⁴ NTT DATA AIVista     ⁵ University of Minnesota',
     W/2, 151, 17, align='center', max_width=W-100)
text('* Equal contribution.   † Work done while at AWS.', W/2, 184, 14.5,
     col=MUTED, align='center', max_width=W-100)

X1, X2, X3, CW = 46, 734, 1422, 632

# LEFT: motivation, model-level sharing, paper/code access.
heading('Shared prompts in RL training', X1, 238, CW)
para('GRPO and DAPO train on multiple responses to each prompt. Standard packing repeats '
     'that prompt through every transformer layer.', X1, 289, CW, max_h=108)
text('Standard packing', X1, 399, 20, col=RED)
for i, fill in enumerate(RESP):
    yy = 440+i*46
    text(str(i+1), X1+8, yy+8, 18, col=MUTED)
    node('P  ·  prompt', X1+39, yy, 365, 34, PROMPT, 18)
    node(f'R{i+1}', X1+414, yy, 157, 34, fill, 18)
line(X1+591, 441, X1+605, 441, MUTED)
line(X1+605, 441, X1+605, 566, MUTED)
line(X1+591, 566, X1+605, 566, MUTED)
para(red('Repeated work:')+' prompt norms, projections, self-attention, and MLP computation, '
     'across log-probability passes and policy updates.',
     X1, 590, CW, 20, 27, 81)
callout(red('Insight:')+' Causal masking makes prompt representations independent of subsequent '
        'responses. Process the prompt once and reuse it across the model.',
        X1, 678, CW, 132, 20, 27)

heading('One prompt through the model', X1, 846, CW)
node('P  ·  shared once', X1, 899, 294, 44, PROMPT, 20)
for i, fill in enumerate(RESP):
    node(f'R{i+1}', X1+304+i*110, 899, 100, 44, fill, 19)
line(X1+CW/2, 954, X1+CW/2, 969, MUTED)
line(X1+CW/2, 969, X1+58, 969, MUTED)
arrow(X1+58, 969, X1+58, 982, MUTED)
pipeline = [('Norm', 0, 116), ('QKV / RoPE', 144, 173), ('Attention', 345, 155), ('MLP', 528, 104)]
for j, (label, dx, width) in enumerate(pipeline):
    node(label, X1+dx, 989, width, 42, '#F1F5F7', 17)
    if j < 3:
        arrow(X1+dx+width+4, 1010, X1+pipeline[j+1][1]-5, 1010, MUTED, 1, 5)
text('NµP + ΣᵢRᵢ  →  P + ΣᵢRᵢ', X1+CW/2, 1061, 28, align='center', max_width=CW)
text('8K prompt + four 2K responses: 40K → 16K tokens', X1+CW/2, 1105, 19,
     align='center', max_width=CW)
text('Nµ: same-prompt responses within one microbatch group.', X1, 1140, 15.5,
     col=MUTED, max_width=CW)
for url, dx, label, sublabel in [
    (PAPER, 60, 'Paper', None),
    (FA2_CODE, 259, 'DualKV–FA2', 'Source code'),
    (FA3_CODE, 458, 'DualKV–FA3', 'Source code'),
]:
    qr(url, X1+dx, 1180, 91)
    text(label, X1+dx+45.5, 1279, 15.5, align='center')
    if sublabel:
        text(sublabel, X1+dx+45.5, 1300, 13, col=MUTED, align='center')

# CENTER: actual FA2 mechanism, with a concise FA3 extension note.
heading('Two KV regions, one softmax', X2, 238, CW)
para(red('Forward (FA2):')+' Compute prompt self-attention once. Each response reads shared '
     'prompt KV and its private KV directly, with causal masking and one running softmax.', X2, 289, CW,
     20, 27, 108)
text('1. Prompt self-attention', X2, 411, 20, True)
node('Prompt Q / K / V', X2, 453, 246, 48, PROMPT, 18)
arrow(X2+256, 477, X2+308, 477, MUTED, 1.3, 7)
node('Standard causal attention', X2+319, 453, 313, 48, '#F1F5F7', 18)
text('2. Fused response attention', X2, 535, 20, True)
rect(X2+173, 578, 459, 176, '#F6F8FA', '#8E989F', .8)
node('Q of\nresponse i', X2, 624, 144, 68, RESP[0], 18)
line(X2+145, 658, X2+161, 658, MUTED)
line(X2+161, 614, X2+161, 675, MUTED)
arrow(X2+161, 614, X2+188, 614, MUTED)
arrow(X2+161, 675, X2+188, 675, MUTED)
node('Shared prompt KV', X2+193, 591, 417, 46, PROMPT, 20)
node('Private response KV', X2+193, 652, 417, 46, RESP[0], 20)
text('One softmax state:  m, ℓ, o', X2+402, 716, 19, align='center', max_width=435)
para(red('No KV expansion:')+' shared prompt KV stays in one buffer.',
     X2, 773, CW, 19, 25, 50)

heading('Shared prompt, summed gradients', X2, 835, CW, 25)
para(red('Backward (FA2):')+' response contributions accumulate in FP32. Autograd adds the '
     'prompt self-attention gradient.', X2, 881, CW, 19, 25, 75)
for i, fill in enumerate(RESP):
    xx = X2+i*221
    node(f'Response {i+1}\ndKₚ, dVₚ', xx, 969, 190, 51, fill, 17)
    arrow(xx+95, 1026, X2+CW/2, 1053, MUTED, 1, 6)
node('FP32 atomic accumulation', X2+100, 1061, 432, 43, '#F1F5F7', 20)
arrow(X2+CW/2, 1110, X2+CW/2, 1128, MUTED, 1, 6)
node('Cast once', X2+232, 1134, 168, 34, '#F1F5F7', 18)
node('Prompt self-attention\ngradient', X2, 1180, 217, 46, '#F1F5F7', 16)
arrow(X2+223, 1203, X2+294, 1203, MUTED, 1, 6)
arrow(X2+CW/2, 1173, X2+CW/2, 1184, MUTED, 1, 6)
c.setStrokeColor(color(BLACK))
c.setFillColor(color('#FFFFFF'))
c.setLineWidth(1)
c.circle(X2+CW/2, H-1203, 16, stroke=1, fill=1)
text('+', X2+CW/2, 1191, 25, align='center')
text('Autograd sum', X2+349, 1194, 19)
text('dKₚ = dKₚ(self) + ΣᵢdKₚ(i)', X2+CW/2, 1240, 25, align='center', max_width=CW)
para(red('FA3 extension:')+' exact softmax merge of two attention partitions; private FP32 '
     'gradient slices reduced before one cast.', X2, 1284, CW, 16.5, 21, 42)

# RIGHT: four compact charts, grouped as in FA3's results column.
heading('Results: kernels and RL training', X3, 238, CW, 25)
para(red('DualKV–FA3 vs FA3.')+' Isolated attention forward + backward; shared prompts '
     'reduce both computation and memory.', X3, 289, CW, 20, 27, 81)
kernel_labels = [[f"{r['P']//1024}K", f"N={r['N']}"] for r in KERNEL]
chart(X3, 389, 301, 'Attention speedup', [r['speedup'] for r in KERNEL], kernel_labels,
      9.0, [0, 2, 4, 6, 8], PURPLE, lambda v: f'{v:.2f}×', baseline=1)
chart(X3+331, 389, 301, 'Memory reduction', [r['memory_reduction_percent'] for r in KERNEL],
      kernel_labels, 100, [0, 20, 40, 60, 80, 100], GREEN, lambda v: f'{v}%', unit='%')
para('H100 SXM 80GB · FP16 · R=2K · H=32, Hkv=8, d=128.<br/>'
     'Four-run mean speedups; peak allocated memory; equal response lengths.<br/>'
     'P (x-axis): prompt length; N: same-prompt responses.',
     X3, 635, CW, 15.5, 21, 63, MUTED)

heading('Faster RL training', X3, 728, CW)
text('LongReason · 8K / 2K prompt / response caps · 32 rollouts', X3+CW/2, 772, 16,
     col=MUTED, align='center', max_width=CW)
train_labels = [r['label'] for r in TRAINING]
chart(X3, 819, 301, 'Policy-update speedup', [r['update'] for r in TRAINING], train_labels,
      4.6, [0, 1, 2, 3, 4], PURPLE, lambda v: f'{v:.2f}×', baseline=1)
chart(X3+331, 819, 301, 'Whole-step speedup', [r['step'] for r in TRAINING], train_labels,
      4.6, [0, 1, 2, 3, 4], ORANGE, lambda v: f'{v:.2f}×', baseline=1)
para('DualKV–FA2 vs FA2. 8B: 8×H100; FA2 mb4 vs DualKV mb4/mb8.<br/>'
     '30B MoE: 16×H100; both mb8; DualKV SP1 vs FA2 SP4.<br/>'
     'Rollout generation is unchanged.', X3, 1063, CW, 15.5, 21, 63, MUTED)
callout(red('At 30B MoE scale:')+' 3.82× faster policy updates;<br/>'
        '3.38× faster complete training steps.', X3, 1154, CW, 80, 20, 27)
heading('Hybrid attention at 64K context', X3, 1253, CW, 23)
para('Gemma-4-31B · 8×H200 · Ulysses SP8. Global / sliding-window attention '
     'with head dimensions 512 / 256.', X3, 1291, CW, 16, 21, 42, MUTED)

text('NeurIPS 2026 · Atlanta', 46, 1334, 10.5, col=MUTED)
text('jiading.gai@siemens.com', W/2, 1334, 10.5, col=MUTED, align='center')
text('140 × 90 cm · FA3-style alternate', W-46, 1334, 10.5, col=MUTED, align='right')
c.save()

(OUT / 'dualkv-poster-fa3-style-copy.txt').write_text('\n\n'.join(COPY)+'\n')
(OUT / 'dualkv-poster-fa3-style-data.json').write_text(json.dumps({
    'layout': 'FA3-inspired open three-column poster', 'canvas_cm': [140, 90],
    'design_reference': REFERENCE,
    'paper_source': 'docs/arxiv_paper/working/v4/main.tex',
    'camera_ready_commit': 'eb7313b',
    'kernel': KERNEL, 'training': TRAINING,
    'qr': {'paper': PAPER, 'dualkv_fa2_source': FA2_CODE, 'dualkv_fa3_source': FA3_CODE},
    'notes': [
        'Kernel plots use DualKV-FA3; end-to-end training uses DualKV-FA2.',
        'Kernel speedups are averages of per-run ratios, not ratios of displayed mean times.',
        'GRPO whole-step speedup at mb8 is 1.66x, matching the camera-ready Table 3.',
        'Gemma-4 64K result demonstrates feasibility, not comparative speedup.',
        'Author affiliations and AWS dagger attribution match the camera-ready paper.',
        'Poster diagrams and charts are original vector drawings; no reference-poster graphics are copied.',
    ]
}, indent=2)+'\n')
(OUT / 'layout-text-boxes.json').write_text(json.dumps(TEXT_BOXES, indent=2)+'\n')
print(PDF)
