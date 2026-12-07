#!/usr/bin/env python3
"""DualKV poster draft. Vector artwork, embedded fonts, no remote assets.

Usage: python build_poster.py --output-dir PATH
Requires reportlab. Canvas: 60 x 42 inches; all layout coordinates use a
2160 x 1512 design grid, uniformly scaled 2x into PDF points.
"""
from pathlib import Path
import argparse, json, math, os
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, Color, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.graphics import renderPDF
import reportlab

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', type=Path, default=ROOT / 'output')
args = parser.parse_args()
OUT = args.output_dir.resolve()
OUT.mkdir(parents=True, exist_ok=True)

font_candidates = [
    Path(os.environ.get('DUALKV_FONT_DIR', '/nonexistent')),
    Path('/Users/jiadinggai/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/libreoffice-headless/libreoffice/LibreOfficeDev.app/Contents/Resources/fonts/truetype'),
    Path('/usr/share/fonts/truetype/dejavu'),
]
font_dir = next((p for p in font_candidates if (p/'DejaVuSans.ttf').exists() and (p/'DejaVuSans-Bold.ttf').exists()), None)
if font_dir:
    pdfmetrics.registerFont(TTFont('Body', str(font_dir/'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('Bold', str(font_dir/'DejaVuSans-Bold.ttf')))
else:
    bundled = Path(reportlab.__file__).parent/'fonts'
    pdfmetrics.registerFont(TTFont('Body', str(bundled/'Vera.ttf')))
    pdfmetrics.registerFont(TTFont('Bold', str(bundled/'VeraBd.ttf')))
pdfmetrics.registerFontFamily('Body', normal='Body', bold='Bold', italic='Body', boldItalic='Bold')

W,H = 2160,1512
SCALE=2
BLUE='#007FA8'; DARK='#102C3C'; TEXT='#17252D'; MUTED='#526572'
LINE='#2A92B5'; LIGHT='#EAF4F8'; PALE='#F5F9FA'; GRAY='#DDE5E9'
ORANGE='#D97935'; GREEN='#318778'; PURPLE='#886BA7'
RESP=[ORANGE,GREEN,PURPLE]
PAPER='https://arxiv.org/abs/2605.15422'
CODE='https://github.com/amazon-science/dualkv-flash-attn-for-rl'
FA3_CODE='https://github.com/JiadingGai/dualkv-flash-attn-for-rl/tree/fa3_devel'
PDF=OUT/'dualkv-neurips2026-poster-draft.pdf'
c=canvas.Canvas(str(PDF), pagesize=(W*SCALE,H*SCALE), pageCompression=1)
c.setTitle('DualKV | NeurIPS 2026 poster draft')
c.setAuthor('Jiading Gai, Shuai Zhang, Xiang Song, Bernie Wang, George Karypis')
c.setSubject('Shared-prompt Flash Attention for efficient RL training. arXiv:2605.15422v4 plus validated H100 FA3 rebuttal experiments.')
c.scale(SCALE,SCALE)
CONTENT=[]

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
    CONTENT.append(s)

def para(s,x,y,w,size=20,leading=28,bold=False,col=TEXT,max_h=200):
    st=ParagraphStyle('p',fontName='Bold' if bold else 'Body',fontSize=size,leading=leading,textColor=color(col),spaceAfter=0)
    p=Paragraph(s,st);pw,ph=p.wrap(w,max_h)
    assert ph<=max_h+.1,(s,ph,max_h)
    p.drawOn(c,x,H-y-ph)
    CONTENT.append(s)
    return y+ph

def tag(s,x,y,w,h,fill=LIGHT,col=DARK,size=18,bold=True):
    rect(x,y,w,h,fill, radius=5)
    text(s,x+w/2,y+(h-size)/2-1,size,bold,col,'center',max_width=w-12)

def heading(letter,title,x,y,w):
    text(letter,x,y+2,23,True,BLUE)
    text(title,x+34,y,28,True,TEXT,max_width=w-34)

def qr(url,x,y,size):
    widget=QrCodeWidget(url,barLevel='M',barBorder=4)
    x0,y0,x1,y1=widget.getBounds(); scale=size/(x1-x0)
    d=Drawing(size,size,transform=[scale,0,0,scale,0,0]);d.add(widget)
    rect(x,y,size,size,'#FFFFFF')
    renderPDF.draw(d,c,x,H-y-size)
    c.linkURL(url,(x,H-y-size,x+size,H-y),relative=1,thickness=0)

def flow_box(s,x,y,w,h,fill=LIGHT,size=18):
    rect(x,y,w,h,fill,stroke=LINE,lw=1,radius=4)
    lines=s.split('\n');start=y+(h-len(lines)*(size+3))/2
    for i,l in enumerate(lines):text(l,x+w/2,start+i*(size+3),size,True,DARK,'center',max_width=w-10)

# TITLE BAND
rect(0,0,W,200,BLUE)
for title_line,yy in [
    ('DualKV: Shared-Prompt Flash Attention for Efficient',27),
    ('RL Training with Large Rollouts and Long Contexts',89),
]:
    text(title_line,40,yy,51,True,'#FFFFFF',max_width=1570)
text('Jiading Gai¹*†   Shuai Zhang²*   Xiang Song³†   Bernie Wang²   George Karypis⁴†',40,145,23,False,'#FFFFFF',max_width=1690)
text('¹ Siemens DAI     ² Amazon Web Services     ³ Google     ⁴ University of Minnesota',40,177,18,False,'#FFFFFF',max_width=1680)
for url,xx,label,caption in [
    (PAPER,1650,'Paper',None),
    (CODE,1825,'DualKV–FA2','Source code'),
    (FA3_CODE,2000,'DualKV–FA3','Source code'),
]:
    qr(url,xx,28,123)
    text(label,xx+61.5,159,18,True,'#FFFFFF','center',max_width=163)
    if caption:
        text(caption,xx+61.5,181,14,False,'#FFFFFF','center',max_width=163)

# GRID: 2x2 left + 3x1 right.
LX=44; BX=758; RX=1472; CW=644
line(730,219,730,1457,lw=2)
line(1444,219,1444,1457,lw=2)
line(28,744,1444,744,lw=2)
line(1444,435,2132,435,lw=2)
line(1444,902,2132,902,lw=2)

# A: PROBLEM
heading('A','Why RL repeats prompt work',LX,225,CW)
para('RL training evaluates many responses to one prompt. Standard packing repeats that prompt through every transformer layer, duplicating activations, per-token computation, and prompt self-attention.',LX,272,CW,20,28,max_h=112)
text('Same prompt, different responses',LX,404,17,True,MUTED)
for i,col in enumerate(RESP):
    yy=440+i*48
    text(f'{i+1}',LX+9,yy+9,18,True,MUTED)
    rect(LX+38,yy,352,35,LIGHT,BLUE,1.5,3)
    text('P  ·  prompt',LX+214,yy+8,18,True,BLUE,'center')
    rect(LX+397,yy,151,35,col,radius=3)
    text(f'R{i+1}',LX+472.5,yy+8,18,True,'#FFFFFF','center')
line(LX+568,442,LX+580,442,MUTED)
line(LX+580,442,LX+580,570,MUTED)
line(LX+568,570,LX+580,570,MUTED)
text('Nμ',LX+594,489,22,True,BLUE)
text('copies',LX+586,519,15,False,MUTED)
text('Repeated work: norms · projections · attention · MLP',LX,588,19,True,DARK,max_width=CW)
text('Where DualKV accelerates an RL step',LX,632,17,True,MUTED)
stage_x=[LX,LX+154,LX+322,LX+490]; widths=[136,150,150,154]
labels=['Rollout','Old-policy\nlog-probs','Reference\nlog-probs','Policy\nupdate']
for i,(xx,ww,lab) in enumerate(zip(stage_x,widths,labels)):
    flow_box(lab,xx,662,ww,58,GRAY if i==0 else LIGHT,17)
    if i<3:arrow(xx+ww+2,691,stage_x[i+1]-3,691,BLUE,1.5,5)
text('DAPO omits the reference pass in these experiments.',LX,726,13.5,False,MUTED)

# B: CORE IDEA
heading('B','One prompt through the model',BX,225,CW)
para('Causal masking makes prompt hidden states independent of the response that follows. DualKV processes one prompt per group through the entire model; each response still attends to that prompt and its own history.',BX,272,CW,20,28,max_h=140)
text('Single-prompt packing',BX,404,17,True,MUTED)
rect(BX,440,320,52,LIGHT,BLUE,1.5,4)
text('P  ·  shared once',BX+160,454,20,True,BLUE,'center')
for i,col in enumerate(RESP):
    xx=BX+328+i*105
    rect(xx,440,98,52,col,radius=4)
    text(f'R{i+1}',xx+49,454,20,True,'#FFFFFF','center')
arrow(BX+322,504,BX+322,529,BLUE,2,7)
for j,lab in enumerate(['Norm','QKV / RoPE','Attention','MLP']):
    xx=BX+j*167
    flow_box(lab,xx,539,143,45,LIGHT,17)
    if j<3:arrow(xx+145,561,xx+162,561,BLUE,1.5,5)
rect(BX,605,CW,63,PALE,radius=5)
text('Nμ P + Σᵢ Rᵢ   →   P + Σᵢ Rᵢ',BX+CW/2,622,29,True,DARK,'center',max_width=CW-20)
text('8K prompt + four 2K responses: 40K → 16K tokens',BX,682,18,True,BLUE,max_width=CW)
text('Nμ = same-prompt responses in one microbatch group.',BX,715,16,False,MUTED,max_width=CW)

# C: FORWARD
heading('C','Two KV regions, one softmax',LX,771,CW)
para('<b>FA2 implementation.</b> Compute prompt self-attention once. Each response reads shared prompt KV and private response KV directly, with one online-softmax state and the original causal mask.',LX,817,CW,20,28,max_h=112)
text('1   Prompt self-attention',LX,942,19,True,DARK)
flow_box('Prompt Q / K / V',LX+6,977,253,50,LIGHT,18)
arrow(LX+270,1002,LX+334,1002,BLUE,2,8)
flow_box('Standard causal attention',LX+345,977,299,50,PALE,17)
text('2   Fused DualKV response attention',LX,1057,19,True,DARK)
rect(LX+135,1093,509,201,PALE,LINE,1.5,6)
tag('Q of response i',LX,1156,157,50,fill=ORANGE,col='#FFFFFF',size=16)
line(LX+158,1181,LX+180,1181,ORANGE,2)
line(LX+180,1136,LX+180,1197,ORANGE,2)
arrow(LX+180,1136,LX+198,1136,ORANGE,2,5)
arrow(LX+180,1197,LX+198,1197,ORANGE,2,5)
flow_box('Shared prompt KV',LX+202,1112,422,48,LIGHT,19)
flow_box('Private KV of response i',LX+202,1173,422,48,'#F8EEE5',18)
text('ONE running softmax state:  m, ℓ, o',LX+390,1246,18,True,BLUE,'center',max_width=460)
text('Reads two buffers directly; no prompt-KV expansion.',LX,1316,18,True,DARK,max_width=CW)
rect(LX,1351,CW,61,LIGHT,radius=4)
para('<b>FA3 extension:</b> two attention partitions, combined by an exact softmax merge.',LX+12,1359,CW-24,18,23,max_h=46)
rect(LX,1420,CW,35,LIGHT,radius=4)
text('First response-token logits come from the last prompt row.',LX+12,1429,16,False,DARK,max_width=CW-24)

# D: BACKWARD
heading('D','Shared prompt, summed gradients',BX,771,CW)
para('<b>FA2 implementation.</b> Responses atomically accumulate prompt KV gradients in FP32, followed by one cast. Autograd adds the prompt self-attention contribution. Gradients are equivalent in exact arithmetic.',BX,817,CW,20,28,max_h=112)
for i,col in enumerate(RESP):
    xx=BX+i*221
    flow_box(f'Response {i+1}\ndKₚ, dVₚ',xx,955,199,66,[ '#F8EEE5','#EAF4F1','#F1EDF7'][i],18)
    arrow(xx+99.5,1026,BX+CW/2,1080,col,2,7)
flow_box('FP32 atomic accumulation',BX+87,1090,470,63,LIGHT,22)
arrow(BX+CW/2,1160,BX+CW/2,1189,BLUE,2,7)
tag('Cast once',BX+211,1199,222,48,LIGHT,DARK,19)
arrow(BX+CW/2,1253,BX+CW/2,1281,BLUE,2,7)
flow_box('Prompt self-attention\ngradient',BX,1265,241,61,PALE,17)
arrow(BX+246,1297,BX+293,1297,BLUE,2,7)
c.setStrokeColor(color(BLUE));c.setFillColor(white);c.setLineWidth(2)
c.circle(BX+CW/2,H-1297,19,stroke=1,fill=1)
text('+',BX+CW/2,1282,28,True,BLUE,'center')
text('Autograd sum',BX+353,1286,18,True,DARK)
rect(BX,1338,CW,50,PALE,radius=5)
text('dKₚ = dKₚ(self) + Σᵢ dKₚ(i)',BX+CW/2,1350,25,True,DARK,'center',max_width=CW-20)
text('Same sum for dVₚ; private response gradients stay separate.',BX,1393,15.5,False,MUTED,max_width=CW)
rect(BX,1416,CW,39,LIGHT,radius=4)
text('FA3: private FP32 slices → FP32 reduction → one cast.',BX+12,1427,17,True,DARK,max_width=CW-24)

# E: TL;DR
heading('E','TL;DR',RX,225,CW)
para('Share one prompt through the model.<br/>Sum gradients from every response.',RX,270,CW,20,24,bold=True,col=BLUE,max_h=48)
text('3.38×',RX,325,34,True,BLUE)
text('faster training steps',RX+145,333,21,True,DARK,max_width=CW-145)
text('30B MoE · 16×H100 · DualKV SP1 vs FA2 SP4',RX,363,14,False,MUTED,max_width=CW)
text('7.82×',RX,382,34,True,BLUE)
text('faster attention vs FA3',RX+145,390,21,True,DARK,max_width=CW-145)
text('Forward + backward · H100 · FP16 · 64K prompt / N=16',RX,416,13.5,False,MUTED,max_width=CW)

# F: LAYER & KERNEL
# Move the original 1005..1472 panel to 435..902 (467 units tall).
c.saveState()
c.translate(0,570)
heading('F','Kernel & layer efficiency',RX,1027,CW)
text('Up to 7.82× faster attention vs FA3',RX,1069,23,True,BLUE,max_width=CW)
text('Forward + backward · H100 SXM 80GB · FP16 · R=2K',RX,1100,15,False,MUTED,max_width=CW)
text('Qwen3 GQA · Mean speedup across four runs',RX,1123,14.5,False,MUTED,max_width=CW)
fa3_rows=[
    {'prompt':4096,'N':28,'speedup':1.21,'memory_reduction_percent':36},
    {'prompt':16384,'N':28,'speedup':3.49,'memory_reduction_percent':72},
    {'prompt':32768,'N':16,'speedup':5.30,'memory_reduction_percent':77},
    {'prompt':32768,'N':28,'speedup':6.00,'memory_reduction_percent':78},
    {'prompt':65536,'N':16,'speedup':7.82,'memory_reduction_percent':81},
]
gx=RX+178; gu=390/8
for tick in [0,1,2,4,6,8]:
    xx=gx+tick*gu
    line(xx,1147,xx,1295,'#9BAFB9' if tick==1 else '#D7E2E7',1 if tick==1 else .7,[3,3] if tick==1 else None)
    text(f'{tick}×',xx,1305,12.5,False,MUTED,'center')
for i,row in enumerate(fa3_rows):
    yy=1150+i*31
    text(f"P={row['prompt']//1024}K, N={row['N']}",RX,yy+3,16,False,DARK,max_width=170)
    rect(gx,yy,row['speedup']*gu,22,BLUE)
    text(f"{row['speedup']:.2f}×",gx+row['speedup']*gu+8,yy+2,17,True,BLUE,max_width=70)
text('Up to 81% lower peak allocated memory',RX,1332,21,True,BLUE,max_width=CW)
text('81% reduction at P=64K, N=16 · FA3 → DualKV-FA3',RX,1360,14,False,MUTED,max_width=CW)
line(RX,1385,RX+CW,1385,'#BED6E0',1)
text('Decoder layer: 3.30× faster than Prefix Grouper',RX,1397,18,True,DARK,max_width=CW)
text('232.1 → 70.3 ms · peak memory 25.8 → 6.5 GB',RX,1422,16,False,DARK,max_width=CW)
text('PG → DualKV-FA2 · H100 / BF16 · P=8K · mb8 · R=131-2048',RX,1446,13,False,MUTED,max_width=CW)
c.restoreState()

# G: TRAINING
# Move the original 435..1005 panel to 902..1472 (570 units tall).
c.saveState()
c.translate(0,-467)
heading('G','Faster RL training',RX,457,CW)
text('LongReason · prompt / response caps: 8K / 2K · 32 rollouts',RX,499,16,False,MUTED,max_width=CW)
rect(RX,533,17,17,BLUE);text('Policy update',RX+25,532,17,True,DARK)
rect(RX+214,533,17,17,DARK);text('Whole step',RX+239,532,17,True,DARK)
text('Speedup vs FA2 ↑',RX+CW,533,16,False,MUTED,'right')
plot_x=RX+291; plot_w=290; unit=plot_w/4.05
data=[
('8B GRPO','both mb4 · 8×H100',1.63,1.48,'1.63×'),
('8B GRPO','DK mb8 / FA2 mb4 · 8×H100',2.09,1.64,'≈2.1×'),
('8B DAPO','DK mb8 / FA2 mb4 · 8×H100',2.47,1.82,'2.47×'),
('30B MoE GRPO','both mb8 · SP1 / SP4 · 16×H100',3.82,3.38,'3.82×'),
]
for t in range(5):
    xx=plot_x+t*unit
    line(xx,575,xx,839,'#C9D9E0',.8,[3,4] if t==1 else None)
    text(str(t)+'×',xx,850,13,False,MUTED,'center')
for i,(name,scope,a,b,astr) in enumerate(data):
    yy=579+i*66
    text(name,RX,yy+2,18,True,DARK)
    text(scope,RX,yy+27,13.5,False,MUTED,max_width=282)
    rect(plot_x,yy,a*unit,18,BLUE)
    rect(plot_x,yy+24,b*unit,18,DARK)
    text(astr,plot_x+a*unit+7,yy-1,15,True,BLUE,max_width=70)
    text(f'{b:.2f}×',plot_x+b*unit+7,yy+23,15,True,DARK,max_width=70)
para('Less repeated work → larger feasible microbatches.<br/>MoE also avoids SP communication. Rollout generation is unchanged.',RX,881,CW,16,23,max_h=69)
rect(RX,945,CW,47,LIGHT,radius=4)
text('64K Gemma-4-31B + Ulysses SP',RX+12,951,18,True,BLUE,max_width=CW-24)
text('8×H200 · SP8 · hybrid global / sliding-window attention',RX+12,975,14,False,DARK,max_width=CW-24)
c.restoreState()

# FOOTER
line(28,1472,2132,1472,LINE,1.5)
text('* Equal contribution.  † Work done while at AWS.',36,1486,12.5,False,MUTED)
text('Evidence: arXiv:2605.15422v4 + H100 FA3 rebuttal experiments',730,1486,12.5,False,MUTED)
text('NeurIPS 2026 · Draft 04 · provisional 60 × 42 in',2124,1486,12.5,False,MUTED,'right')
c.save()

(OUT/'dualkv-poster-copy.txt').write_text('\n\n'.join(CONTENT)+'\n')
(OUT/'dualkv-poster-data.json').write_text(json.dumps({
 'source':'https://arxiv.org/abs/2605.15422v4','canvas_inches':[60,42],
 'status':'draft04; print dimensions provisional',
 'training_speedups':[{'workload':n,'scope':s,'update':a,'step':b,'update_display':label} for n,s,a,b,label in data],
 'layer':{'gpu':'H100','dtype':'BF16','prompt':8192,'microbatch':8,'response_range':[131,2048],
          'FA2_ms':245.4,'PrefixGrouper_ms':232.1,'DualKV_ms':70.3,'PG_peak_GB':25.8,'DualKV_peak_GB':6.5},
 'kernel':{'gpu':'H100 SXM 80GB','dtype':'FP16','response':2048,'response_lengths':'equal',
           'query_heads':32,'kv_heads':8,'head_dim':128,'baseline':'FA3','method':'DualKV-FA3',
           'metric':'forward + backward; sum of separately measured phase medians',
           'aggregation':'mean of per-run speedup ratios across four independent benchmark invocations',
           'warmups_per_phase':5,'measurements_per_phase':10,'independent_runs':4,
           'memory_metric':'torch.cuda.max_memory_allocated', 'rows':fa3_rows,
           'source':'../../rebuttal/shared_experiments.md; completed H100 FA3 panel',
           'logs':'../../dualkv-flash-attn-for-rl/agent_space/runpod_h100_artifacts/522a210-cu128-torch290-sm90/table1_extension_4x/run_0{1,2,3,4}.log'},
 'qr':{'paper':PAPER,'code':CODE,'fa3_code':FA3_CODE},
 'notes':['GRPO update printed approximately2.1x because active figure and prose use slightly different means.',
          'Whole-step GRPO ratios use Table3; MoE includes SP1 versus SP4.',
          'Ambiguous H100 training-memory and MFU figures intentionally omitted.',
          'Gemma capability is feasibility evidence, not a comparative speedup.',
          'FA3 results are isolated kernel measurements, not end-to-end DualKV-FA3 training.',
          'FA3 speedups are mean per-run ratios: the 64K result rounds to 7.82x; ratio of mean latencies rounds to 7.81x.',
          'C and D show the FA2 implementation, with separate FA3 extension notes.',
          'The FA3 rebuttal experiments are additional evidence not included in the bibliography-only arXiv v4 update.']
},indent=2)+'\n')
print(PDF)
