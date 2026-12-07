#!/usr/bin/env python3
"""DualKV technical poster, version 3. Separate from both earlier versions.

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
parser.add_argument('--output-dir', type=Path, default=ROOT.parents[1] / 'outputs' / 'technical-v3')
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
for name, filename in [('Body', 'DejaVuSans.ttf'), ('Bold', 'DejaVuSans-Bold.ttf'), ('Mono', 'DejaVuSansMono.ttf')]:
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

PDF = OUT / 'dualkv-neurips2026-poster-technical-v3.pdf'
c = canvas.Canvas(str(PDF), pagesize=(140 * CM, 90 * CM), pageCompression=1)
c.setTitle('DualKV: Shared-Prompt Flash Attention for Efficient RL Training with Large Rollouts and Long Contexts')
c.setAuthor('Jiading Gai, Shuai Zhang, Xiang Song, Bernie Wang, George Karypis')
c.setSubject('NeurIPS 2026 poster; technical version 3; forward/backward algorithms; camera-ready results.')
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
    p = Paragraph(math_markup(s), ParagraphStyle('body', fontName='Body', fontSize=size,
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


def math_markup(s):
    return (s.replace('<sub>', '<sub rise="20%" size="70%">')
             .replace('<super>', '<super rise="45%" size="70%">'))


def equation(s, x, y, w, size=24, leading=34):
    p = Paragraph(math_markup(s), ParagraphStyle('equation', fontName='Body', fontSize=size,
                  leading=leading, alignment=1, textColor=color(BLACK)))
    _, ph = p.wrap(w, 80)
    assert ph <= leading+.1, (s, ph, w)
    p.drawOn(c, x, H-y-ph)
    COPY.append(s)
    TEXT_BOXES.append({'text': s, 'box': [x, y, w, ph]})


def code_block(lines, x, y, w, size=17.5, leading=24, label='', highlights=None):
    highlights = highlights or {}
    top = 45 if label else 16
    h = top+len(lines)*leading+12
    rect(x, y, w, h, '#F5F6F7')
    if label:
        text(label, x+14, y+13, 15.5, col=MUTED, max_width=w-28)
    for i, s in enumerate(lines):
        yy = y+top+i*leading
        if i in highlights:
            rect(x+6, yy-3, w-12, leading, highlights[i])
        width = pdfmetrics.stringWidth(s, 'Mono', size)
        assert width <= w-30, (s, width, w-30)
        c.setFont('Mono', size)
        c.setFillColor(color(BLACK))
        c.drawString(x+15, H-yy-size*.80, s)
        COPY.append(s)
        TEXT_BOXES.append({'text': s, 'box': [x+15, yy, width, size]})
    return y+h


# Version 3: 28% / 42% / 30% of usable content width.
XL, XC, XR = 48, 625, 1473
WL, WC, WR = 541, 812, 579
TITLE = 'DualKV: Shared-Prompt Flash Attention for Efficient RL Training with Large Rollouts and Long Contexts'
text(TITLE, W/2, 24, 36, align='center', max_width=W-90)
text('Jiading Gai¹*†   Shuai Zhang²*   Xiang Song³†   Bernie Wang⁴†   George Karypis⁴˒⁵†',
     W/2, 82, 23, align='center', max_width=W-100)
text('¹ Siemens     ² Amazon Web Services     ³ Google     ⁴ NTT DATA AIVista     ⁵ University of Minnesota',
     W/2, 120, 16.5, align='center', max_width=W-100)
text('* Equal contribution.   † Work done while at AWS.', W/2, 151, 13.5,
     col=MUTED, align='center', max_width=W-100)

# LEFT: one before/after figure, scaling, and the RL integration contract.
heading('Share the prompt once', XL, 200, WL, 26)
para('GRPO and DAPO train on multiple responses per prompt. Standard packing repeats '
     'prompt activations and computation at every layer.', XL, 246, WL, 19, 25, 100)
text('FA2: repeated prompts', XL, 336, 18.5, col=RED)
for i, fill in enumerate(RESP):
    yy = 370+i*39
    text(str(i+1), XL+5, yy+7, 17, col=MUTED)
    node('P', XL+28, yy, 302, 30, PROMPT, 18)
    node(f'R{i+1}', XL+340, yy, [144, 107, 164][i], 30, fill, 17)
text('DualKV: one shared prompt', XL, 500, 18.5, col=RED)
node('P', XL, 535, 217, 38, PROMPT, 20)
for i, (dx, width, fill) in enumerate(zip([226, 338, 424], [103, 77, 117], RESP)):
    node(f'R{i+1}', XL+dx, 535, width, 38, fill, 17)
line(XL+WL/2, 581, XL+WL/2, 594, MUTED)
line(XL+WL/2, 594, XL+45, 594, MUTED)
arrow(XL+45, 594, XL+45, 608, MUTED, 1, 5)
model_ops = [('Norm', 0, 90), ('QKV / RoPE', 111, 136), ('Attention', 268, 139), ('MLP', 428, 113)]
for j, (label, dx, width) in enumerate(model_ops):
    node(label, XL+dx, 616, width, 32, '#F1F5F7', 15.5)
    if j < 3:
        arrow(XL+dx+width+3, 632, XL+model_ops[j+1][1]-4, 632, MUTED, 1, 4)

rect(XL, 682, WL, 102, PALE_BLUE)
text('Token reduction', XL+14, 695, 16, col=RED)
text('ρ =', XL+61, 727, 28)
equation('N<sub>µ</sub>P + Σ<sub>i</sub>R<sub>i</sub>', XL+165, 701, 316, 24, 34)
line(XL+164, 739, XL+483, 739, BLACK, 1)
equation('P + Σ<sub>i</sub>R<sub>i</sub>', XL+165, 742, 316, 24, 34)
text('Nµ: same-prompt responses in one microbatch group.', XL, 793, 15.2,
     col=MUTED, max_width=WL)
text('P=8K, Nµ=4, R=2K: 40K → 16K tokens (2.5×).', XL+WL/2, 820, 16.5,
     align='center', max_width=WL)

heading('DualKV + Ulysses SP', XL, 862, WL, 26)
para(red('Pack before sharding.')+' Partition the deduplicated tokens; '
     'preserve position IDs and loss alignment.', XL, 904, WL, 17.5, 23, 46)
node('Sequence shard\nT/S tokens · H heads', XL, 972, 195, 70,
     '#F1F5F7', 15)
node('DualKV kernel unchanged\nT tokens · H/S heads', XL+319, 972, 222, 70,
     PROMPT, 15)
arrow(XL+199, 989, XL+315, 989, MUTED, 1.3, 6)
text('all-to-all', XL+257, 969, 12.5, col=RED, align='center')
arrow(XL+315, 1024, XL+199, 1024, MUTED, 1.3, 6)
text('inverse exchange', XL+257, 1030, 11.5, col=MUTED, align='center')
text('T: padded packed length; H: query heads; S: SP degree.',
     XL, 1054, 14.5, col=MUTED, max_width=WL)
text('First response tokens may live on other ranks.', XL, 1089, 17, True,
     max_width=WL)
equation('h<sub>g</sub> = AllReduce<sub>sum</sub>('
         '1[r=owner(g)] h<sub>g</sub><super>(r)</super>)',
         XL, 1119, WL, 20, 31)
para('Only group g’s owner contributes its last prompt hidden row. '
     'Every rank uses it for first-token log-probabilities.',
     XL, 1158, WL, 16.5, 22, 44)
text('Extra shared-row payload: one vector/group, independent of context.',
     XL, 1210, 13.5, col=MUTED, max_width=WL)
rect(XL, 1240, WL, 84, PALE_BLUE)
text('Gemma-4-31B · 64K · SP8 · 8×H200', XL+12, 1250, 17, True,
     max_width=WL-24)
text('Global d512 / SWA d256 · N=16 · 78.9 GB/GPU peak allocated',
     XL+12, 1277, 13.6, col=MUTED, max_width=WL-24)
text('Separate first-token log-prob parity: max|Δ|=0 (SP1/2/4/8).',
     XL+12, 1301, 13.2, col=MUTED, max_width=WL-24)

# CENTER TOP: actual buffer selection and one online softmax per query row.
heading('DualKV–FA2: fused forward', XC, 200, WC, 27)
para('Call 1 computes prompt self-attention once. Call 2 processes all responses using '
     'shared prompt KV and private response KV.', XC, 246, WC, 19, 25, 50)
text('Response call: physical buffers', XC, 315, 17.5, True, max_width=375)
rect(XC+129, 352, 246, 166, '#F6F8FA', '#9DA7AC', .8)
node('Qᵢ', XC, 412, 94, 55, RESP[0], 24)
line(XC+95, 439, XC+113, 439, MUTED)
line(XC+113, 388, XC+113, 467, MUTED)
arrow(XC+113, 388, XC+138, 388, MUTED)
arrow(XC+113, 467, XC+138, 467, MUTED)
node('Kₚ, Vₚ: one copy', XC+142, 366, 220, 45, PROMPT, 17)
node('Kᵢ, Vᵢ: private', XC+142, 445, 220, 45, RESP[0], 17)
text('No response index on prompt KV.', XC+187, 531, 15.5, col=MUTED,
     align='center', max_width=375)

FORWARD = [
    'm,l,o = -inf,0,0',
    'for n in reversed(valid_tiles(i)):',
    '  K,V = select_buffer(n,i)',
    '  S = mask(Q @ K.T / sqrt(d))',
    '  m,l,o = online_update(m,l,o,S,V)',
    'O = o / l',
    'LSE = m + log(l)',
]
code_block(FORWARD, XC+400, 308, 412, 16.0, 23,
           label='Per response query tile Q', highlights={4: PALE_BLUE})
text('Carry (m, ℓ, o) across both buffers.', XC+606, 539, 16, col=RED,
     align='center', max_width=412)
text('Full causal attention: response row r', XC, 580, 17.5, True)
node('Kₚ: 0…P−1', XC, 613, 264, 39, PROMPT, 16.5)
node('Kᵢ: 0…r', XC+273, 613, 205, 39, RESP[0], 16.5)
node('Kᵢ: >r\nmasked', XC+487, 613, 121, 39, '#E8EBED', 13)
node('Kⱼ, j≠i\nexcluded', XC+617, 613, 195, 39, '#F5E3E3', 13)
text('Mask each buffer’s partial tail; nP = ceil(P / BN).', XC, 665, 16, col=MUTED,
     max_width=WC)

# CENTER MIDDLE: compressed dK/dV algorithm, not just a conceptual sum.
heading('DualKV–FA2: backward kernel', XC, 708, WC, 27)
text('Shared tile: Nµ concurrent writers. Private tile: one response owner.',
     XC, 753, 18, col=RED, max_width=WC)
BACKWARD = [
    'D = rowsum(dO * O); zero_fp32(AK, AV)',
    'parallel (n,i,h):             # KV tile, response, head',
    '  K,V = select_KV(n,i,h); gK,gV = 0',
    '  for Q,dO,LSE,D in causal_query_tiles(i,n):',
    '    Pi = exp(mask(Q @ K.T / sqrt(d)) - LSE)',
    '    dS = Pi * (dO @ V.T - D)',
    '    gK += dS.T @ Q / sqrt(d); gV += Pi.T @ dO',
    '  if n < nP: atomicAdd(AK[n,h],gK); atomicAdd(AV[n,h],gV)',
    '  else:      store_private(i,n-nP,h,cast(gK),cast(gV))',
    'after kernel: dKp_resp,dVp_resp = cast(AK),cast(AV)',
]
code_block(BACKWARD, XC, 792, WC, 17.6, 23.4,
           label='KV-gradient path · gK/gV and AK/AV are FP32 · cast = input dtype',
           highlights={7: '#F8E8E8', 8: '#E8F1E8', 9: PALE_BLUE})
equation('dK<sub>P</sub> = dK<sub>P</sub><super>self</super> + Σ<sub>i</sub>dK<sub>P</sub><super>(i)</super>'
         '   (same for dV<sub>P</sub>)', XC, 1095, WC, 24, 36)
para('The shared response sum is cast once after all blocks finish; autograd adds the prompt '
     'self-attention contribution. The dQ scratch/conversion path follows FA2 and is omitted above.',
     XC, 1142, WC, 16.5, 22, 44, MUTED)

# CENTER BOTTOM: explicitly separate the FA3 implementation from fused FA2.
rect(XC, 1210, WC, 115, PALE_BLUE)
text('DualKV–FA3: partition, merge, FP32 reduction', XC+14, 1222, 22, True,
     max_width=WC-28)
para('Same Q, two output/LSE pairs: prompt (O<sub>c</sub>, L<sub>c</sub>), '
     'causal response (O<sub>r</sub>, L<sub>r</sub>).',
     XC+14, 1258, WC-28, 16.5, 22, 22)
equation('L = logaddexp(L<sub>c</sub>, L<sub>r</sub>),   '
         'O = e<super>L<sub>c</sub>−L</super>O<sub>c</sub> + '
         'e<super>L<sub>r</sub>−L</super>O<sub>r</sub>', XC+14, 1289, WC-28, 22, 32)

# RIGHT: two larger charts. Memory is an aligned numeric column.
heading('Kernel and training results', XR, 200, WR, 25)
text('DualKV–FA3 vs FA3', XR, 246, 20, col=RED)
text('H100 SXM 80GB · FP16 · fwd + bwd · R=2K', XR, 281, 16.5,
     col=MUTED, max_width=WR)
text('P / Nµ', XR, 329, 16, True)
text('Speedup', XR+255, 329, 16, True, align='center')
text('Memory ↓', XR+WR, 329, 16, True, align='right')
gx, gw = XR+110, 285
for tick in [0, 1, 2, 4, 6, 8]:
    xx = gx+tick*gw/8
    line(xx, 361, xx, 616, '#A5ADB2' if tick==1 else GRID, .8,
         [3, 3] if tick==1 else None)
    text(f'{tick}×', xx, 627, 13, col=MUTED, align='center')
for i, row in enumerate(KERNEL):
    yy = 369+i*53
    text(f"{row['P']//1024}K / {row['N']}", XR, yy+5, 17, max_width=103)
    bw = row['speedup']*gw/8
    rect(gx, yy, bw, 27, PURPLE)
    text(f"{row['speedup']:.2f}×", gx+bw+6, yy+4, 17, True, max_width=72)
    text(f"{row['memory_reduction_percent']}%", XR+WR, yy+4, 17, True, GREEN, 'right')
para('Five warmups, ten timings/phase; four-run mean speedups.<br/>'
     'Peak allocated memory; equal response lengths.<br/>'
     'H=32, Hkv=8, d=128. P: prompt length.', XR, 663, WR, 15.5, 21, 63, MUTED)

text('DualKV–FA2 vs FA2: RL training', XR, 763, 23, True, max_width=WR)
rect(XR, 807, 13, 13, PURPLE)
text('Policy update', XR+20, 805, 16)
rect(XR+187, 807, 13, 13, ORANGE)
text('Whole step', XR+207, 805, 16)
text('Speedup ↑', XR+WR, 805, 15, col=MUTED, align='right')
tgx, tgw = XR+187, 295
for tick in [0, 1, 2, 3, 4]:
    xx = tgx+tick*tgw/4
    line(xx, 849, xx, 1144, GRID, .7, [3, 3] if tick==1 else None)
    text(f'{tick}×', xx, 1157, 12.5, col=MUTED, align='center')
train_names = ['8B GRPO · mb4', '8B GRPO · mb8', '8B DAPO · mb8', '30B MoE · mb8']
train_scopes = ['8×H100 · both mb4', '8×H100 · FA2 mb4', '8×H100 · FA2 mb4', '16×H100 · SP1 / SP4']
for i, (row, name, scope) in enumerate(zip(TRAINING, train_names, train_scopes)):
    yy = 856+i*77
    text(name, XR, yy+1, 16.5, True, max_width=178)
    text(scope, XR, yy+29, 12.5, col=MUTED, max_width=178)
    for j, (metric, fill) in enumerate([('update', PURPLE), ('step', ORANGE)]):
        value = row[metric]
        bw = value*tgw/4
        rect(tgx, yy+j*25, bw, 18, fill)
        text(f'{value:.2f}×', tgx+bw+6, yy+j*25, 15.5, True, max_width=72)
para('LongReason · 8K / 2K caps · 32 rollouts. MoE: both mb8;<br/>'
     'DualKV SP1 vs FA2 SP4. Rollout generation is unchanged.', XR, 1185, WR, 13.5, 18, 36, MUTED)
for url, dx, label, sublabel in [
    (PAPER, 47, 'Paper', None),
    (FA2_CODE, 245, 'DualKV–FA2', 'Source code'),
    (FA3_CODE, 443, 'DualKV–FA3', 'Source code'),
]:
    qr(url, XR+dx, 1234, 74)
    text(label, XR+dx+37, 1314, 12.5, align='center')
    if sublabel:
        text(sublabel, XR+dx+37, 1330, 10.5, col=MUTED, align='center')

text('NeurIPS 2026 · Atlanta · technical version 3', XL, 1335, 10.5, col=MUTED)
text('140 × 90 cm · jiading.gai@siemens.com', XC+WC/2, 1335, 10.5, col=MUTED, align='center')
c.save()

(OUT / 'dualkv-poster-technical-v3-copy.txt').write_text('\n\n'.join(COPY)+'\n')
(OUT / 'dualkv-poster-technical-v3-data.json').write_text(json.dumps({
    'version': 3, 'layout': 'open columns, 28/42/30 widths; kernels and Ulysses SP emphasis',
    'canvas_cm': [140, 90], 'design_reference': REFERENCE,
    'paper_source': 'docs/arxiv_paper/working/v4/main.tex',
    'camera_ready_commit': 'eb7313b',
    'kernel': KERNEL, 'training': TRAINING,
    'sequence_parallelism': {
        'backend': 'Ulysses',
        'implementation_branch': 'gemma4-dev',
        'implementation_commit': 'ded08e9cb5ad3f306190ef406a34690d20121aad',
        'implementation_url': 'https://github.com/amazon-science/dualkv-flash-attn-for-rl/tree/gemma4-dev',
        'packing_order': 'group and repack before sequence padding and rank slicing',
        'attention_exchange': 'gather sequence / scatter heads, unchanged DualKV, inverse all-to-all',
        'shared_row_collective': 'sum all-reduce of owner-masked hidden vectors before LM projection',
        'extra_payload': 'one hidden vector per prompt group',
        'parity_scope': 'first-response-token log-probabilities vs SP1',
        'tested_sp_degrees': [1, 2, 4, 8], 'reported_max_abs_difference': 0,
        'gemma4': {'model': 'Gemma-4-31B', 'context': 65536, 'sp': 8,
                   'gpu': 'H200', 'gpu_count': 8, 'rollouts': 16,
                   'peak_allocated_memory_gb_per_gpu': 78.9},
    },
    'algorithms': {'forward': FORWARD, 'backward_kv_gradients': BACKWARD},
    'qr': {'paper': PAPER, 'dualkv_fa2_source': FA2_CODE, 'dualkv_fa3_source': FA3_CODE},
    'notes': [
        'Forward and backward pseudocode describe the FA2 extension, not the FA3 implementation.',
        'Backward pseudocode elides the inherited FA2 dQ scratch and conversion path.',
        'The shared gradient cast occurs after all main-kernel blocks complete; autograd adds the self-attention contribution separately.',
        'The FA3 exact-merge equation is per response query: both partitions use the same query.',
        'DualKV repacking precedes Ulysses sequence sharding; standard all-to-all exchanges wrap the unchanged attention kernel.',
        'Shared first-token log-probabilities use a sum all-reduce with only the owner contributing the last-prompt hidden vector.',
        'The additional shared-row payload is one hidden vector per prompt group, independent of context length; this does not describe the standard Ulysses all-to-all payload.',
        'Kernel results use DualKV-FA3; full training uses DualKV-FA2.',
        'Kernel speedups are means of per-run ratios; memory metric is peak allocated memory.',
        'GRPO mb8 whole-step speedup is 1.66x, matching camera-ready Table 3.',
        'All earlier poster variants are preserved as separate source and output files.',
    ]
}, indent=2)+'\n')
(OUT / 'layout-text-boxes.json').write_text(json.dumps(TEXT_BOXES, indent=2)+'\n')
print(PDF)
