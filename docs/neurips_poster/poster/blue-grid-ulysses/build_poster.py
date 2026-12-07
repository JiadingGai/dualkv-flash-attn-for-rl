#!/usr/bin/env python3
"""DualKV poster draft. Vector artwork, embedded fonts, no remote assets.

Usage: python build_poster.py --output-dir PATH
Requires ReportLab and pypdf. The 2352 x 1512 design grid scales to 140 x 90 cm.
"""
from io import BytesIO
from pathlib import Path
import argparse
import math
import os
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.graphics import renderPDF

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', type=Path, default=ROOT.parents[1] / 'outputs' / 'blue-grid-ulysses')
args = parser.parse_args()
OUT = args.output_dir.resolve()
OUT.mkdir(parents=True, exist_ok=True)

font_candidates = [
    Path(os.environ['DUALKV_FONT_DIR']).expanduser() if os.environ.get('DUALKV_FONT_DIR') else None,
    Path('/usr/share/fonts/truetype/dejavu'),
    Path('/usr/local/share/fonts'),
    Path('/opt/homebrew/share/fonts'),
    Path.home() / 'Library/Fonts',
]
font_dir = next(
    (path for path in font_candidates if path and all(
        (path / name).is_file() for name in ('DejaVuSans.ttf', 'DejaVuSans-Bold.ttf')
    )),
    None,
)
if font_dir is None:
    parser.error('Set DUALKV_FONT_DIR to the directory containing DejaVuSans.ttf and DejaVuSans-Bold.ttf.')
pdfmetrics.registerFont(TTFont('Body', str(font_dir / 'DejaVuSans.ttf')))
pdfmetrics.registerFont(TTFont('Bold', str(font_dir / 'DejaVuSans-Bold.ttf')))
pdfmetrics.registerFontFamily('Body', normal='Body', bold='Bold', italic='Body', boldItalic='Bold')

W,H = 2352,1512
SCALE=90 * 72 / (2.54 * H)
BLUE='#007FA8'; DARK='#102C3C'; TEXT='#17252D'; MUTED='#526572'
LINE='#2A92B5'
RULE='#A0ABB4'; AXIS='#48545D'; GRID='#DADFE3'
PROMPT_FILL='#C8DBE9'; RESPONSE_FILL='#F4F4F3'; RESULT_BLUE='#285A80'
PAPER='https://arxiv.org/abs/2605.15422'
CODE='https://github.com/amazon-science/dualkv-flash-attn-for-rl'
FA3_CODE='https://github.com/JiadingGai/dualkv-flash-attn-for-rl/tree/fa3_devel'
FA4_CODE='https://github.com/JiadingGai/dualkv-flash-attn-for-rl/tree/fa4_devel'
PDF=OUT/'dualkv-neurips2026-poster-ulysses-preview.pdf'
base_pdf = BytesIO()
latex_pdf = PdfReader(ROOT / 'equations.pdf')
latex_pages = {
    name: latex_pdf.pages[latex_pdf.get_destination_page_number(destination)]
    for name, destination in latex_pdf.named_destinations.items()
}
equation_overlays = []
c=canvas.Canvas(base_pdf, pagesize=(W*SCALE,H*SCALE), pageCompression=1)
c.setTitle('DualKV | NeurIPS 2026 poster draft')
c.setAuthor('Jiading Gai, Shuai Zhang, Xiang Song, Bernie Wang, George Karypis')
c.setSubject('Shared-prompt Flash Attention for efficient RL training. arXiv:2605.15422v5, NeurIPS 2026 camera-ready paper.')
c.scale(SCALE,SCALE)

def color(v):
    return HexColor(v) if isinstance(v,str) else v

def rect(x,y,w,h,fill=None,stroke=None,lw=1,radius=0):
    c.setLineWidth(lw)
    if fill: c.setFillColor(color(fill))
    if stroke: c.setStrokeColor(color(stroke))
    if radius:
        c.roundRect(x,H-y-h,w,h,radius,fill=bool(fill),stroke=bool(stroke))
    else:
        c.rect(x,H-y-h,w,h,fill=bool(fill),stroke=bool(stroke))

def line(x1,y1,x2,y2,col=LINE,lw=1.5,dash=None):
    c.saveState(); c.setStrokeColor(color(col)); c.setLineWidth(lw)
    if dash: c.setDash(*dash)
    c.line(x1,H-y1,x2,H-y2); c.restoreState()

def arrow(x1,y1,x2,y2,col=DARK,lw=2,head=8):
    line(x1,y1,x2,y2,col,lw)
    theta=math.atan2(y2-y1,x2-x1)
    pts=[(x2,y2),(x2-head*math.cos(theta-.48),y2-head*math.sin(theta-.48)),(x2-head*math.cos(theta+.48),y2-head*math.sin(theta+.48))]
    p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    p.close();c.setFillColor(color(col));c.drawPath(p,fill=1,stroke=0)

def text(s,x,y,size=20,bold=False,col=TEXT,align='left',max_width=None):
    font='Bold' if bold else 'Body'
    if max_width:
        assert pdfmetrics.stringWidth(s,font,size)<=max_width+.2,(s,pdfmetrics.stringWidth(s,font,size),max_width)
    c.setFillColor(color(col));c.setFont(font,size)
    baseline=H-y-size*.80
    if align=='center':c.drawCentredString(x,baseline,s)
    elif align=='right':c.drawRightString(x,baseline,s)
    else:c.drawString(x,baseline,s)

def equation(name, x, y, width, height, *, center=False):
    """Place a LaTeX equation in a box on the top-down poster grid."""
    page = latex_pages[name]
    bounds = page.cropbox
    natural_width, natural_height = float(bounds.width), float(bounds.height)
    scale = min(1, width / natural_width, height / natural_height)
    formula_width, formula_height = natural_width * scale, natural_height * scale
    left = x + (width - formula_width) / 2 if center else x
    bottom = H - y - (height + formula_height) / 2
    transform = (
        Transformation()
        .translate(-float(bounds.left), -float(bounds.bottom))
        .scale(SCALE * scale)
        .translate(left * SCALE, bottom * SCALE)
    )
    equation_overlays.append((page, transform))

def para(s,x,y,w,size=20,leading=28,bold=False,col=TEXT,max_h=200):
    st=ParagraphStyle('p',fontName='Bold' if bold else 'Body',fontSize=size,leading=leading,textColor=color(col),spaceAfter=0)
    p=Paragraph(s,st);pw,ph=p.wrap(w,max_h)
    assert ph<=max_h+.1,(s,ph,max_h)
    p.drawOn(c,x,H-y-ph)
    return y+ph

def token_segment(s,x,y,w,h,fill,*,subscript=None):
    rect(x,y,w,h,fill,AXIS,.8)
    if subscript is None:
        text(s,x+w/2,y+3,17,True,DARK,'center',max_width=w-12)
        return
    label_width = pdfmetrics.stringWidth(s, 'Bold', 17)
    subscript_width = pdfmetrics.stringWidth(subscript, 'Bold', 10)
    label_x = x + (w - label_width - subscript_width) / 2
    text(s, label_x, y+3, 17, True, DARK)
    text(subscript, label_x+label_width, y+12, 10, True, DARK)

def heading(letter,title,x,y,w):
    text(letter,x,y+2,23,True,BLUE)
    text(title,x+34,y,28,True,TEXT,max_width=w-34)

def qr(url, x, y, size):
    corner_radius = 6
    inset = 2  # Keep the square quiet zone inside the rounded tile.
    code_size = size - 2 * inset
    widget = QrCodeWidget(
        url, barLevel='M', barBorder=4, barFillColor=color(DARK),
        barWidth=code_size, barHeight=code_size,
    )
    drawing = Drawing(code_size, code_size)
    drawing.add(widget)
    rect(x, y, size, size, '#FFFFFF', radius=corner_radius)
    renderPDF.draw(drawing, c, x + inset, H - y - size + inset)
    c.linkURL(url, (x, H - y - size, x + size, H - y), relative=1, thickness=0)

# TITLE BAND
rect(0,0,W,200,BLUE)
for title_line,yy in [
    ('DualKV: Shared-Prompt Flash Attention for Efficient',27),
    ('RL Training with Large Rollouts and Long Contexts',89),
]:
    text(title_line,40,yy,51,True,'#FFFFFF',max_width=1570)
text('Jiading Gai¹*†   Shuai Zhang²*   Xiang Song³†   Bernie Wang⁴†   George Karypis⁴˒⁵†',40,145,23,False,'#FFFFFF',max_width=1690)
text('¹ Siemens     ² Amazon Web Services     ³ Google     ⁴ NTT DATA AIVista     ⁵ University of Minnesota',40,177,18,False,'#FFFFFF',max_width=1680)
qr_size = 6 * H / 90  # 6 cm on the 90 cm tall print.
qr_top = 36
for url, center, label in (
    (PAPER, 1728.5, 'Paper'),
    (CODE, 1903.5, 'DualKV–FA2'),
    (FA3_CODE, 2078.5, 'DualKV–FA3'),
    (FA4_CODE, 2253.5, 'DualKV–FA4'),
):
    qr(url, center - qr_size / 2, qr_top, qr_size)
    text(label, center, qr_top + qr_size + 10, 18, True, '#FFFFFF', 'center', max_width=163)

# GRID: 2x2 left + 3x1 right.
LX=44; BX=758; RX=1472; CW=644
line(730,219,730,1457,RULE,1)
line(1444,219,1444,1457,RULE,1)
line(28,744,1444,744,RULE,1)
RW = W - RX - 44
line(1444,578,W-28,578,RULE,1)
line(1444,1063,W-28,1063,RULE,1)

# A: STANDARD RL TRAINING AND PROMPT REDUNDANCY
heading('A', 'Why RL training repeats prompt work', LX, 225, CW)
text('GRPO / DAPO', LX, 290, 15.5, True, DARK, max_width=124)
training_stages = (
    ('Rollout', LX+158, MUTED),
    ('old_log_prob', LX+270, BLUE),
    ('[ref_log_prob]', LX+420, BLUE),
    ('Policy update', LX+575, BLUE),
)
for label, x, stage_color in training_stages:
    text(label, x, 290, 16, False, stage_color, 'center')
text('GRPO only', LX+420, 272, 13, False, MUTED, 'center')
for (left_label, left_x, _), (right_label, right_x, _) in zip(training_stages, training_stages[1:]):
    start = left_x + pdfmetrics.stringWidth(left_label, 'Body', 16) / 2 + 9
    end = right_x - pdfmetrics.stringWidth(right_label, 'Body', 16) / 2 - 9
    arrow(start, 297, end, 297, AXIS, 1, 5)
response_subscripts = ('1', '2', 'N')
standard_x, dualkv_x = LX+106, LX+376
cell_prompt_left, cell_prompt_right = 9, 91
cell_response_left, cell_response_width = 178, 58
row_height, row_pitch = 22, 27

text('Standard training', standard_x+122, 320, 17.5, True, DARK, 'center')
text('DualKV training', dualkv_x+122, 320, 17.5, True, DARK, 'center')
line(LX, 342, LX+CW, 342, RULE, .85)
line(LX, 436, LX+CW, 436, RULE, .85)
line(LX+364, 342, LX+364, 528, RULE, .85)

for label, top, backward in (('Forward', 351, False), ('Backward', 445, True)):
    middle = top + row_pitch
    center = middle + row_height/2
    text(label, LX, center-8, 16.5, True, DARK, max_width=99)
    for index, subscript in enumerate(response_subscripts):
        y = top + index*row_pitch
        mid = y + row_height/2
        token_segment('P', standard_x+cell_prompt_left, y,
                      cell_prompt_right-cell_prompt_left, row_height, PROMPT_FILL)
        for x in (standard_x, dualkv_x):
            token_segment('R', x+cell_response_left, y,
                          cell_response_width, row_height, RESPONSE_FILL, subscript=subscript)

        left = standard_x+cell_prompt_right+5
        right = standard_x+cell_response_left-5
        if backward:
            arrow(right, mid, left, mid, AXIS, 1.35, 6)
        else:
            arrow(left, mid, right, mid, AXIS, 1.35, 6)

    token_segment('P', dualkv_x+cell_prompt_left, middle,
                  cell_prompt_right-cell_prompt_left, row_height, PROMPT_FILL)
    left = dualkv_x+cell_prompt_right+5
    right = dualkv_x+cell_response_left-5
    branch = dualkv_x + (160 if backward else 126)
    line(branch, center-row_pitch, branch, center+row_pitch, BLUE, 1.4)
    for index in range(len(response_subscripts)):
        y = top + index*row_pitch + row_height/2
        if backward:
            line(right, y, branch, y, BLUE, 1.4)
        else:
            arrow(branch, y, right, y, BLUE, 1.4, 6)

    if backward:
        sum_x = dualkv_x+113
        rect(sum_x, center-11, 29, 22, '#FFFFFF', BLUE, 1)
        text('Σ', sum_x+14.5, center-8.5, 16.5, True, BLUE, 'center')
        arrow(branch, center, sum_x+31, center, BLUE, 1.4, 6)
        arrow(sum_x-3, center, left, center, BLUE, 1.4, 6)
    else:
        line(left, center, branch, center, BLUE, 1.4)

text('Backward arrows trace response contributions to prompt KV gradients.',
     LX, 534, 14.5, False, MUTED, max_width=CW)
text('Scope · Decoder-only models with causal self-attention',
     LX, 553, 16.5, True, BLUE, max_width=CW)
text('At every layer, all N sequences have identical prompt hidden states.',
     LX, 575, 15.5, False, TEXT, max_width=CW)

equation('packing', LX+10, 597, CW-20, 41, center=True)
para('P is prompt length and R<sub>i</sub> is response i’s length in tokens.<br/>'
     'N is the number of same-prompt responses in one GPU microbatch.',
     LX, 645, CW, 13.5, 16, col=MUTED, max_h=34)
text('256K prompt + 16 × 2K responses · 4,128K → 288K tokens (14.3×)',
     LX, 682, 16, True, BLUE, max_width=CW)
para('<b>VeRL pipeline</b> · Keep responses to the same prompt in one GPU microbatch.<br/>'
     'Skip balance_batch and disable shuffling.',
     LX, 706, CW, 14.7, 15.5, max_h=31)

# B: LOGICAL MASK AND PHYSICAL ATTENTION INPUTS
heading('B', 'Two calls, two KV regions', BX, 225, CW)

line(BX, 270, BX+CW, 270, RULE, .85)
line(BX, 375, BX+CW, 375, RULE, .85)
text('Baseline · Attention per prompt–response pair · Eq. (2)',
     BX+14, 280, 17, True, DARK, max_width=CW-28)
equation('baseline-attention', BX+14, 300, CW-28, 51, center=True)
text('Q, K, V are query, key, value projections. M is the causal mask. d is head dimension.',
     BX+14, 357, 14, False, MUTED, max_width=CW-28)

text('Split query rows at P', BX, 385, 18, True, DARK)
mask_x, mask_y, cell = BX+62, 437, 40
mask_labels = ('P', 'R₁', 'R₂', 'R₃')
text('Key', mask_x+2*cell, 405, 14, True, MUTED, 'center')
text('Query', BX, 420, 14, True, MUTED)
for index, label in enumerate(mask_labels):
    text(label, mask_x+cell*(index+.5), 421, 15.5, True, DARK, 'center')
    text(label, BX+32, mask_y+cell*index+12, 15.5, True, DARK, 'center')
for query in range(4):
    for key in range(4):
        x, y = mask_x+cell*key, mask_y+cell*query
        fill = PROMPT_FILL if key == 0 and query > 0 else '#FFFFFF'
        rect(x, y, cell, cell, fill, RULE, .8)
        if query == key:
            c.setFillColor(color(PROMPT_FILL if query == 0 else '#DBE0E4'))
            triangle = c.beginPath()
            triangle.moveTo(x+1, H-y-1)
            triangle.lineTo(x+1, H-y-cell+1)
            triangle.lineTo(x+cell-1, H-y-cell+1)
            triangle.close()
            c.drawPath(triangle, fill=1, stroke=0)
text('Shading marks visible keys.', BX, 610, 14.5, False, MUTED, max_width=236)

input_x, input_width = BX+252, CW-252
text('Call 1 · Prompt self-attention · Eq. (3)', input_x+12, 410, 16.5, True, DARK,
     max_width=input_width-24)
equation('prompt-attention', input_x+12, 429, input_width-24, 32)
text('Compute the identical prompt outputs once.',
     input_x+12, 467, 15.5, False, DARK, max_width=input_width-24)

line(input_x+12, 494, BX+CW, 494, RULE, .85)
text('Call 2 · DualKV response pass · Eq. (4)', input_x+12, 510, 16.5, True, DARK,
     max_width=input_width-24)
equation('response-attention', input_x+12, 531, input_width-24, 33)
para('Each response reads shared prompt KV and its private KV from separate buffers.',
     input_x+12, 565, input_width-24, 15.5, 18, max_h=36)
text('Brackets denote logical concatenation along tokens.',
     input_x+12, 610, 14, False, MUTED, max_width=input_width-24)

line(BX, 632, BX+CW, 632, RULE, .85)
text('Shared prompt gradient · Eq. (6)', BX+14, 641, 17, True, DARK, max_width=CW-28)
equation('prompt-gradient', BX+14, 659, CW-28, 52, center=True)
text('ℒ is the training loss. The same sum applies to Vₚ.',
     BX+14, 714, 15.5, False, MUTED, max_width=CW-28)

# C: FA2 FORWARD
heading('C', 'DualKV–FA2 forward kernel', LX, 771, CW)
line(LX, 817, LX+CW, 817, RULE, .85)
line(LX, 963, LX+CW, 963, RULE, .85)
text('FA2 forward · one CUDA block per query tile', LX+14, 828, 18, True, DARK,
     max_width=CW-28)
equation('fa2-forward-summary', LX+14, 850, CW-28, 103)

text('DualKV · Physical tiles, logical keys', LX, 981, 18.5, True, DARK, max_width=376)
equation('prompt-tile-count', LX+385, 974, 105, 31)
equation('kv-tile-width', LX+494, 974, 26, 31)
text('keys per tile', LX+522, 981.5, 16, False, MUTED, max_width=CW-522)

region_width = 312
for x, title, condition, key_start_equation, fill, tail_width in (
    (LX, 'Shared prompt KV', 'prompt-tile-condition', 'prompt-tile-offset', PROMPT_FILL, 65),
    (LX+332, 'Private response KV', 'response-tile-condition', 'response-tile-offset', RESPONSE_FILL, 19),
):
    text(title, x, 1018, 18, True, DARK, max_width=232)
    equation(condition, x+240, 1013, 72, 25, center=True)
    for tile in range(3):
        rect(x+tile*106, 1044, 100, 24, fill, AXIS, .8)
    padding_x = x + region_width - tail_width
    rect(padding_x, 1044, tail_width, 24, '#E0E4E7', AXIS, .8)
    for hatch_offset in range(-18, tail_width, 6):
        start = max(0, hatch_offset)
        end = min(tail_width, hatch_offset + 24)
        line(padding_x+start, 1068-(start-hatch_offset),
             padding_x+end, 1068-(end-hatch_offset), AXIS, .55)
    text('Logical key start', x, 1111, 15.5, False, MUTED, max_width=132)
    equation(key_start_equation, x+138, 1104, region_width-138, 27)

carry_center = LX + CW/2
line(carry_center+77, 1090, LX+CW-5, 1090, AXIS, 1.2)
arrow(carry_center-77, 1090, LX+5, 1090, AXIS, 1.2, 6)
equation('tile-carry', carry_center-77, 1076, 154, 28, center=True)

line(LX, 1148, LX+CW, 1148, RULE, .85)
line(LX, 1411, LX+CW, 1411, RULE, .85)
text('DualKV forward · one CUDA thread block per response query tile', LX+14, 1161, 16.75, True, DARK,
     max_width=CW-28)
line(LX+14, 1183, LX+CW-14, 1183, RULE, .85)
equation('dualkv-forward-algorithm', LX+14, 1188, CW-28, 158)
line(LX+14, 1350, LX+CW-14, 1350, RULE, .85)
softmax_legend = 'm = running max · ℓ = running sum of the max-shifted weights'
text(softmax_legend, LX+14, 1356, 14.5, False, MUTED, max_width=CW-84)
equation('softmax-shifted-weight',
         LX+20+pdfmetrics.stringWidth(softmax_legend, 'Body', 14.5), 1351, 50, 22)
text('o = weighted value sum · n = physical KV tile index · r = 0-based response row',
     LX+14, 1372, 14.5, False, MUTED, max_width=CW-28)
para('s<sub>k</sub> = scaled score at zero-based key offset k · diagonal stripes = padding',
     LX+14, 1387, CW-28, 14.5, 17, col=MUTED, max_h=17)

text('DualKV supports FlashAttention-3 and FlashAttention-4.', LX+14, 1427, 18, True, BLUE, max_width=CW-28)

# D: DUALKV BACKWARD AND SHARED-PROMPT GRADIENT ACCUMULATION
heading('D', 'DualKV–FA2 backward kernel', BX, 771, CW)
para('Call 2 returns gradients for response queries, shared prompt KV, '
     'and private response KV:', BX, 817, CW, 18, 23, max_h=46)
equation('dualkv-backward-outputs', BX+10, 867, CW-20, 32, center=True)
text('For one prompt tile and head, response CTAs share gradient addresses.',
     BX, 921, 16.5, False, TEXT, max_width=CW)

text('Direct stores race', BX, 969, 17, True, DARK)
address_x = BX+131
address_width = 127
rect(address_x, 991, address_width, 74, stroke=AXIS, lw=.85)
for suffix, y in (('1', 1006), ('2', 1030), ('N', 1054)):
    para(f'CTA<sub>{suffix}</sub>', BX, y-9, 57, 15.5, 17, True, DARK, max_h=17)
    para(f'store g<sub>{suffix}</sub>', BX+65, y-21, 62, 12.5, 14, False, TEXT, max_h=14)
    arrow(BX+60, y, address_x-3, y, AXIS, 1.2, 6)
text('Same gradient', address_x+address_width/2, 1010, 13.5, True, DARK,
     'center', max_width=address_width-8)
text('address', address_x+address_width/2, 1029, 14, False, TEXT,
     'center', max_width=address_width-8)

precision_x = BX+275
text('Atomic accumulation', precision_x, 969, 17, True, DARK)
for y, method, effect, ink, bold in (
    (998, 'BF16 atomicAdd', 'BF16 rounding per add', MUTED, False),
    (1030, 'DualKV FP32 atomics', 'One FP16/BF16 cast', BLUE, True),
):
    text(method, precision_x, y, 14.5, True, ink, max_width=179)
    arrow(precision_x+183, y+7, precision_x+195, y+7, ink, 1.2, 5)
    text(effect, precision_x+201, y, 14.5, bold, ink, max_width=CW-476)

line(BX, 1088, BX+CW, 1088, RULE, .85)
line(BX, 1453, BX+CW, 1453, RULE, .85)
text('DualKV backward · one CUDA thread block per KV tile',
     BX+14, 1101, 18, True, DARK, max_width=CW-28)
line(BX+14, 1123, BX+CW-14, 1123, RULE, .85)
equation('dualkv-backward-algorithm', BX+14, 1128, CW-28, 229)
equation('dualkv-backward-prompt-cast', BX+14, 1360, CW-28, 19)
line(BX+14, 1382, BX+CW-14, 1382, RULE, .85)
equation('dualkv-backward-legend', BX+14, 1388, CW-28, 34)
para('Autograd sums the prompt KV gradients from Calls 1 and 2 (Eq. 6).',
     BX+14, 1428, CW-28, 16, 20, max_h=20)

# E: MATCHED H100 ATTENTION KERNEL BENCHMARKS
heading('E','Attention Kernel Speedup for Training',RX,225,RW)
text('H100 SXM 80 GB · FP16 · Qwen3-8B dimensions · 2K-token responses',
     RX,265,14,False,MUTED,max_width=RW)

# FA2 values are means of matched per-run ratios from 4 H100 logs.
# FA3 values retain the camera-ready Table 13 rounding of the same runs.
# Tuples give forward, backward, combined speedup and peak memory reduction.
kernel_rows = [
    ('4K', 28, (1.53, 1.71, 1.66, 63), (0.98, 1.31, 1.21, 36)),
    ('16K', 28, (3.93, 3.79, 3.82, 85), (3.47, 3.50, 3.49, 72)),
    ('32K', 16, (5.43, 5.23, 5.28, 86), (5.45, 5.24, 5.30, 77)),
    ('32K', 28, (6.27, 6.05, 6.11, 90), (6.31, 5.89, 6.00, 78)),
    ('64K', 16, None, (8.22, 7.67, 7.82, 81)),
]
# Shared workload columns and two groups of four metrics.
workload_width, comparison_gap = 134, 20
comparison_width = (RW - workload_width - comparison_gap) / 2
metric_widths = (78, 78, 84, comparison_width - 240)
metrics = ('Fwd', 'Bwd', 'Total', 'Memory ↓')
comparison_left = RX+workload_width
comparison_columns = []
for index, baseline in enumerate(('FA2', 'FA3')):
    start = comparison_left + index * (comparison_width + comparison_gap)
    centers = []
    x = start
    for width in metric_widths:
        centers.append(x+width/2)
        x += width
    comparison_columns.append(centers)
    text(f'DualKV–{baseline} vs {baseline}', start+comparison_width/2, 297,
         18, True, DARK, 'center', max_width=comparison_width)
    line(start+5, 322, start+comparison_width-5, 322, RULE, .9)
    for metric, center, width in zip(metrics, centers, metric_widths):
        text(metric, center, 333, 16, True,
             RESULT_BLUE if metric == 'Total' else DARK, 'center', max_width=width-8)

prompt_x, rollouts_x = RX+31, RX+98
text('Prompt', prompt_x, 334, 14, True, DARK, 'center', max_width=62)
text('Rollouts', rollouts_x, 326, 13, True, DARK, 'center', max_width=66)
text('per prompt', rollouts_x, 341, 11.5, False, DARK, 'center', max_width=66)
line(RX, 359, RX+RW, 359, AXIS, 1)
for index, (prompt, rollouts, *comparisons) in enumerate(kernel_rows):
    y = 372+30*index
    text(prompt, prompt_x, y, 17, True, DARK, 'center')
    text(str(rollouts), rollouts_x, y, 17, False, TEXT, 'center')
    for centers, values in zip(comparison_columns, comparisons):
        if values is None:
            text('FA2 OOM · DualKV–FA2 completes', (centers[0]+centers[-1])/2,
                 y+2, 14, False, MUTED, 'center', max_width=comparison_width-16)
            continue
        labels = [f'{value:.2f}×' for value in values[:3]] + [f'{values[3]}%']
        for column, (label, center, width) in enumerate(zip(labels, centers, metric_widths)):
            total = column == 2
            text(label, center, y, 18, total, RESULT_BLUE if total else TEXT,
                 'center', max_width=width-8)
    line(RX, y+22, RX+RW, y+22, AXIS if index == len(kernel_rows)-1 else GRID, .85)

text('Total compares forward + backward times. Memory ↓ is the reduction in peak allocated memory.',
     RX, 527, 12, False, MUTED, max_width=RW)
text('Speedups are averages from 4 H100 runs. See Table 13 for FA3.',
     RX, 546, 12, False, MUTED, max_width=RW)

# F: END-TO-END RL STEP TIME
heading('F', 'End-to-End RL Training Results', RX, 598, RW)
text('Qwen3-8B · LongReason · 8×H100 · 8K prompt / 2K response caps · 32 rollouts per prompt',
     RX, 625, 15, False, MUTED, max_width=RW)
training_phases = (
    ('Rollout', '#E7EAEC', DARK, 0),
    ('Old-policy log probs', '#C3D5E2', DARK, 100),
    ('Reference log probs', '#687681', '#FFFFFF', 288),
    ('Policy update', RESULT_BLUE, '#FFFFFF', 474),
)
training_right = RX + RW - 32
for phase, fill, _, offset in training_phases:
    rect(RX + offset, 654, 14, 12, fill, AXIS, .65)
    text(phase, RX + offset + 20, 654, 13, False, TEXT)
text('Mean seconds per phase', training_right, 654, 13, False, MUTED, 'right')

# Figure 1 and Table 3 (GRPO) and Table 10 (DAPO).
# Phase seconds, published step seconds, speedup, reserved GiB, MFU, and quality.
training_groups = (
    ('GRPO', 'Val. accuracy', 'step 24', 692, (
        ('FA2 mb4', (247, 131, 129, 520), 1028, 1.00, 106, 35.8, '77.7%'),
        ('FA3 mb4', (249, 124, 123, 569), 1065, 0.97, 106, 32.8, '79.3%'),
        ('DualKV mb4', (247, 63, 64, 319), 693, 1.48, 81, 58.8, '78.0%'),
        ('DualKV mb8', (248, 63, 63, 247), 621, 1.66, 93, 75.8, '78.0%'),
    )),
    ('DAPO', 'Train reward', 'step 25', 832, (
        ('FA2 mb4', (236, 153, 0, 597), 987, 1.00, 106, 30.9, '84.8%'),
        ('FA3 mb4', (234, 142, 0, 543), 919, 1.07, 106, 34.0, '85.9%'),
        ('DualKV mb4', (231, 63, 0, 313), 606, 1.63, 80, 59.3, '85.3%'),
        ('DualKV mb8', (237, 63, 0, 242), 542, 1.82, 93, 77.4, '86.8%'),
    )),
)
training_plot_x = RX + 117
training_time_scale = 0.323
training_row_pitch = 28
training_bar_height = 22
step_x, reserved_x, mfu_x, quality_x = (RX + offset for offset in (529, 613, 692, 771))
text('Step (s)', step_x, 682, 12, True, DARK, 'center')
text('× vs FA2 mb4', step_x, 697, 11, False, MUTED, 'center')
text('Peak reserved', reserved_x, 682, 11.5, True, DARK, 'center')
text('GiB', reserved_x, 697, 11, False, MUTED, 'center')
text('Policy', mfu_x, 682, 12, True, DARK, 'center')
text('MFU', mfu_x, 697, 11, False, MUTED, 'center')
for group, quality_label, checkpoint, header_y, rows in training_groups:
    plot_bottom = header_y + 30 + (len(rows) - 1) * training_row_pitch + training_bar_height / 2
    text(group, RX, header_y - 8, 17, True, TEXT)
    text(quality_label, quality_x, header_y - 10, 12, True, DARK, 'center')
    text(checkpoint, quality_x, header_y + 5, 11, False, MUTED, 'center')
    for tick in (0, 250, 500, 750, 1000):
        x = training_plot_x + tick * training_time_scale
        line(x, header_y + 19, x, plot_bottom, GRID, .65)
        if group == 'GRPO':
            line(x, header_y + 13, x, header_y + 17, AXIS, .8)
            text(f'{tick:,}', x, header_y - 5, 11.5, False, TEXT, 'center')
    line(training_plot_x, header_y + 16,
         training_plot_x + 1075 * training_time_scale, header_y + 16, AXIS, .8)

    for i, (config, phases, total, speedup, reserved, mfu, quality) in enumerate(rows):
        y = header_y + 30 + i * training_row_pitch
        bar_top = y - training_bar_height / 2
        is_dualkv = config.startswith('DualKV')
        text(config, RX, y - 7, 14, is_dualkv, DARK, max_width=110)
        x = training_plot_x
        for seconds, (_, fill, foreground, _) in zip(phases, training_phases):
            if seconds == 0:
                continue
            width = seconds * training_time_scale
            rect(x, bar_top, width, training_bar_height, fill, '#FFFFFF', .65)
            text(str(seconds), x + width / 2, y - 6, 11.5, True, foreground,
                 'center', max_width=width - 2)
            x += width
        rect(training_plot_x, bar_top, x - training_plot_x, training_bar_height, stroke=AXIS, lw=.65)
        text(f'{total:,} · {speedup:.2f}×', step_x, y - 7, 13.5, is_dualkv, DARK,
             'center', max_width=98)
        text(str(reserved), reserved_x, y - 7, 13.5, False, DARK, 'center')
        text(f'{mfu:.1f}%', mfu_x, y - 7, 13.5, False, DARK, 'center')
        text(quality, quality_x, y - 7, 14, is_dualkv, DARK, 'center')
    line(training_plot_x, header_y + 16, training_plot_x, plot_bottom, AXIS, .8)

text('FA2 ran out of memory at mb8. DAPO skips the reference pass.',
     RX, 966, 13, False, MUTED, max_width=560)
text('mb = microbatch size per GPU', training_right, 966, 12, False, MUTED, 'right')
text('Training reward curves track closely over the reported 24–25 steps.',
     RX, 987, 13, False, MUTED, max_width=560)
text('MFU uses original-batch FLOPs.', training_right, 987, 12, False, MUTED, 'right')
line(RX, 1009, training_right, 1009, RULE, .85)
# Table 4, Qwen3-30B-A3B.
text('30B MoE GRPO', RX, 1020, 16, True, DARK)
text('2 nodes · 16×H100', RX + 162, 1022, 14, False, MUTED)
text('3.38× step · 3.82× update · DualKV fits at SP1 · FA2 needs SP4 (SP2 OOM)',
     RX, 1040, 15, False, DARK, max_width=RW)

# G: ULYSSES SEQUENCE PARALLELISM
heading('G','DualKV + Ulysses sequence parallelism',RX,1087,RW)
shape_y = 1140
shape_boxes = [
    (RX, 172, 'sequence-shard', 'Sequence shard'),
    (RX+320, 196, 'head-shard', 'DualKV attention'),
    (RX+RW-172, 172, 'sequence-shard', 'Sequence shard'),
]
for x, width, shape, label in shape_boxes:
    rect(x, shape_y, width, 35, stroke=AXIS, lw=.85)
    equation(shape, x+6, shape_y, width-12, 35, center=True)
    text(label,x+width/2,1181,14.5,True,DARK,'center',max_width=width)
for i, label in enumerate(('All-to-all', 'Inverse all-to-all')):
    x, width, _, _ = shape_boxes[i]
    start = x + width + 9
    end = shape_boxes[i+1][0] - 9
    text(label,(start+end)/2,1129,13.5,False,TEXT,'center',max_width=end-start)
    arrow(start,1157,end,1157,AXIS,1.2,6)
text('Per GPU (tokens × heads) · T = padded packed token count · H = total query heads · S = SP ranks',
     RX,1204,14,False,MUTED,max_width=RW)

line(RX,1225,RX+RW,1225,RULE,.85)
line(RX,1274,RX+RW,1274,RULE,.85)
equation('shared-hidden', RX+12, 1225, 304, 49)
legend_x = RX + 330
for i, definition in enumerate((
    'g = prompt group · r = SP rank (summed over all S ranks)',
    'owner(g), local(g) = rank and local index of g’s last prompt token',
    'h = hidden vector at that rank and index · 1[·] = 1 if true, 0 otherwise',
)):
    text(definition,legend_x,1229+15*i,13,False,MUTED,max_width=RW-342)
text('Sum all-reduce recovers the last prompt hidden vector for first-token scoring.',
     RX,1278,14.5,False,TEXT,max_width=RW)

text('Gemma-4-31B · GRPO on LongReason · 8×H200 · 16 rollouts per prompt · 3 epochs',
     RX,1311,16,True,DARK,max_width=RW)
columns = [RX+10, RX+183, RX+342, RX+641]
line(RX,1332,RX+RW,1332,AXIS,.85)
line(RX,1353,RX+RW,1353,RULE,.85)
for x, label in zip(columns, ('Context', 'SP degree', 'Peak allocated / GPU', 'Policy update')):
    text(label,x,1335,14,True,DARK)
gemma_runs = [
    ('16K', '1', '96.8 GB', '549 s'),
    ('16K', '4', '77.0 GB', '638 s'),
    ('32K', '4', '79.8 GB', '1,242 s'),
    ('64K', '8', '78.9 GB', '3,073 s'),
]
for i, row in enumerate(gemma_runs):
    y = 1353 + i * 20
    for x, value in zip(columns,row):
        text(value,x,y+3,15.5,i==3,TEXT)
line(RX,1433,RX+RW,1433,AXIS,.85)
text('16K SP4 vs. SP1 · 20% lower peak memory · 16% longer policy updates · Table 12, Appendix I',
     RX,1441,13.5,False,MUTED,max_width=RW)

# FOOTER
line(28,1472,W-28,1472,LINE,1.5)
text('* Equal contribution.  † Work done while at AWS.',36,1486,12.5,False,MUTED)
text('Paper: arXiv:2605.15422v5 · NeurIPS camera-ready',730,1486,12.5,False,MUTED)
text('NeurIPS 2026 · 140 × 90 cm',W-36,1486,12.5,False,MUTED,'right')
c.save()

base_pdf.seek(0)
poster = PdfWriter(clone_from=base_pdf)
page = poster.pages[0]
for formula_page, transform in equation_overlays:
    page.merge_transformed_page(formula_page, transform)
page.compress_content_streams()
poster.write(PDF)

print(PDF)
