"""Publication-size editable vector layouts. Requires ReportLab and Arial (or Helvetica)."""
from pathlib import Path
import csv
import math
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "figures"
OUTPUT.mkdir(exist_ok=True)
W = 495
NAVY, TEAL, RUST = "#172F4C","#007568","#AE481F"
DULL, LINE, PALE, MINT = "#435B70","#C8D4DB","#EEF3F7","#E4F4EF"
fonts = ["Helvetica","Helvetica-Bold"]
if Path("C:/Windows/Fonts/arial.ttf").exists():
    for i,f in enumerate(["arial","arialbd"]):
        pdfmetrics.registerFont(TTFont(f, "C:/Windows/Fonts/"+f+".ttf"))
        fonts[i] = f


def rows(name):
    with (HERE/"results"/(name+".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def start(name,h):
    global c,H
    H=h
    c=Canvas(str(OUTPUT/(name+".pdf")),pagesize=(W,h),invariant=1)
    c.setTitle(name.replace("_"," ").title())


def txt(x,y,text,size=8,color=NAVY,bold=False,align="l"):
    font=fonts[int(bold)]
    w=pdfmetrics.stringWidth(text,font,size)
    l=x-{"l":0,"r":w,"c":w/2}[align]
    assert l>=-0.2 and l+w<=W+.2, (text,l,w)
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    c.drawString(l,H-y,text)


def line(x,y,X,Y,col=LINE,width=.65,dash=None):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(col))
    if dash: c.setDash(dash)
    c.line(x,H-y,X,H-Y)
    if dash: c.setDash()


def rect(x,y,w,h,col,r=0):
    c.setFillColor(HexColor(col))
    c.roundRect(x,H-y-h,w,h,r,fill=1,stroke=0)


def arrow(x,y,X,Y,color=DULL):
    line(x,y,X,Y,color,.85)
    angle=math.atan2(Y-y,X-x)
    p=c.beginPath()
    p.moveTo(X,H-Y)
    for a in (angle-.48,angle+.48):
        p.lineTo(X-4.6*math.cos(a),H-Y+4.6*math.sin(a))
    p.close()
    c.setFillColor(HexColor(color))
    c.drawPath(p,fill=1,stroke=0)


def dot(x,y,r,color):
    c.setFillColor(HexColor(color))
    c.circle(x,H-y,r,fill=1,stroke=0)


def box(x,y,w,h,top,sub,col=PALE,ink=NAVY,size=8):
    rect(x,y,w,h,col,2)
    txt(x+w/2,y+h/2-1.5,top,size,ink,True,"c")
    txt(x+w/2,y+h/2+8.2,sub,size-.4,ink,False,"c")


def teacher(y=0):
    txt(2,y+11,"A    Teacher ensemble",10.5,NAVY,True)
    txt(493,y+11,"5 families  /  8 variants  ×  5 folds     /     540.69M parameters",8.4,DULL,False,"r")
    line(2,y+17,493,y+17)
    for x,s in [(3,"Input channels"),(125,"Classifier families"),(287,"Share"),(344,"Aggregation")]:
        txt(x,y+29,s,7.6,DULL,True)
    for i,(inp,family,w) in enumerate([
        ("RGB + NPR + SRM","DenseNet-121   JPEG / mild","10% + 10%"),
        ("RGB + NPR + SRM","Patch16   ResNet-18 MIL","20%"),
        ("15 / 15 / 6 channels","ResNet-50   L2 / L3 / L4","6.67% each"),
        ("RGB + NPR + SRM","SE-ResNeXt-50   mild","20%"),
        ("RGB only","ResNet-50   mild","20%")]):
        yy=y+34+i*16
        rect(2,yy,95,14,PALE,1)
        txt(7,yy+10,inp,7.65,DULL)
        arrow(99,yy+7,119,yy+7)
        rect(122,yy,147,14, MINT if i==0 else PALE,1)
        txt(126,yy+10,family,8,TEAL if i==0 else NAVY,True)
        txt(295,yy+10,w,7.5,NAVY,False,"c")
        line(320,yy+7,328,yy+7,DULL)
    line(328,y+41,328,y+105,DULL)
    arrow(328,y+73,338,y+73)
    rect(341,y+34,152,78,PALE,2)
    txt(348,y+46,"Weighted mean of logits",8.4,NAVY,True)
    txt(348,y+60,"OOF training target",7.8,TEAL,True)
    txt(348,y+71,"8 models that held this image out",7.55)
    line(348,y+78,485,y+78)
    txt(348,y+90,"Ensemble reference",7.8,NAVY,True)
    txt(348,y+101,"Average 5 folds per variant",7.55)
    txt(3,y+125,"L2 and L3 use all 15 channels. L4 uses RGB + NPR. Each fold contributes one classifier per variant.",8,DULL)


def student(y=0):
    txt(2,y+11,"B    Deployed student",10.5,TEAL,True)
    txt(493,y+11,"1 DenseNet-121     /     7,005,281 parameters",8.4,DULL,False,"r")
    line(2,y+17,493,y+17)
    box(3,y+42,57,30,"RGB input","512 × 512")
    line(60,y+57,68,y+57,DULL)
    line(68,y+33,68,y+81,DULL)
    for i,(name,n) in enumerate([("Normalized RGB",3),("NPR residual",3),("SRM filters",9)]):
        cy=y+33+i*24
        arrow(68,cy,78,cy)
        rect(80,cy-9,94,18,MINT,1)
        txt(84,cy+2.8,name,7.8,TEAL,True)
        txt(170,cy+2.8,str(n),8,TEAL,True,"r")
        line(174,cy,181,cy,DULL)
    line(181,y+33,181,y+81,DULL)
    arrow(181,y+57,191,y+57)
    box(193,y+42,54,30,"Concat","15 × 512²")
    arrow(247,y+57,258,y+57)
    txt(376,y+31,"Forensic stem     /     59,936 parameters",8,TEAL,True,"c")
    for i,(stride,dim) in enumerate([(1,"32 × 512²"),(2,"64 × 256²"),(2,"64 × 128²")]):
        x=260+i*81
        box(x,y+42,70,30,"3 × 3   s"+str(stride),dim,MINT,TEAL)
        if i<2: arrow(x+70,y+57,x+80,y+57)
    txt(376,y+86,"Each convolution is followed by BN and SiLU.",7.8,DULL,False,"c")
    line(492,y+57,494,y+57,TEAL)
    line(494,y+57,494,y+98,TEAL)
    line(494,y+98,36,y+98,TEAL)
    arrow(36,y+98,36,y+109,TEAL)
    for i,(depth,out) in enumerate([(6,"256 × 128²"),(12,"512 × 64²"),(24,"1024 × 32²"),(16,"1024 × 16²")]):
        x=3+i*91
        box(x,y+111,67,31,"Dense × "+str(depth),out,MINT,TEAL)
        if i<3:
            arrow(x+67,y+126,x+89,y+126)
            txt(x+78,y+119,"T",7.5,DULL,True,"c")
    arrow(343,y+126,355,y+126)
    box(357,y+111,69,31,"BN + SiLU","GAP   1024")
    arrow(426,y+126,437,y+126)
    box(439,y+111,53,31,"FC   1","Logit",TEAL,"#FFFFFF")
    txt(3,y+155,"T = 1 × 1 projection and 2 × 2 average pooling. Each transition halves channels and spatial dimensions.",7.85,DULL)
    txt(3,y+168,"Training",8,TEAL,True)
    txt(45,y+168,"Dropout 0.2 before FC. Hard labels and OOF scores guide the same network.",8)
    txt(3,y+181,"Inference",8,TEAL,True)
    txt(45,y+181,"Mean logit of original and horizontal flip, then one batch threshold. No teachers or autoencoders.",8)


def architecture():
    start("architecture",331)
    teacher()
    student(145)
    c.save()
    start("teacher",130)
    teacher()
    c.save()
    start("student",187)
    student()
    c.save()


def blend(a,b,p):
    return "#"+"".join(f"{int(int(a[i:i+2],16)*(1-p)+int(b[i:i+2],16)*p):02x}" for i in (1,3,5))


def redundancy():
    start("redundancy",166)
    keys=["densenet","pt16","multiscale","serx","rgb"]
    short=["Dense","Patch","Multi","SE","RGB"]
    txt(2,11,"A   Correlation of test logits",8.8,NAVY,True)
    txt(188,11,"B   OOF change if dropped",8.8,NAVY,True)
    txt(376,11,"C   Params saved (M)",8.8,NAVY,True)
    pair={frozenset([r["a"],r["b"]]):float(r["test_r"]) for r in rows("pairwise")}
    ab={r["removed"]:r for r in rows("ablation")}
    # Subtle separators between panels
    line(179,25,179,138,LINE,.5,[2,3])
    line(369,25,369,138,LINE,.5,[2,3])
    # Panel B grid & ticks (forest plot)
    xx=lambda val: 308+220*val
    for val in [-.4,-.3,-.2,-.1,0,.1]:
        line(xx(val),26,xx(val),137,NAVY if val==0 else LINE,.75 if val==0 else .4)
        txt(xx(val),146.5,f"{val:.1f}",6.6,DULL,False,"c")
    # Panel C grid & ticks (saved parameters bar chart)
    bx0,bscale=378,.49
    for val in [0,50,100,150]:
        gx=bx0+val*bscale
        line(gx,26,gx,137,NAVY if val==0 else LINE,.75 if val==0 else .4)
        txt(gx,146.5,str(val),6.6,DULL,False,"c")
    for i,key in enumerate(keys):
        cy=37+22*i
        # Row labels in A and B
        txt(26,cy+2.4,short[i],6.9,NAVY,True,"r")
        txt(212,cy+2.4,short[i],6.9,NAVY,True,"r")
        # Panel A: compact 5x5 correlation heatmap with subtle rounded corners
        for j,key2 in enumerate(keys):
            cx=43+28.5*j
            if i==0: txt(cx,22.5,short[j],6.6,DULL,False,"c")
            r=1. if i==j else pair[frozenset([key,key2])]
            col=blend("#EFF4F7","#115571",max(0,min(1,(r-.87)/.11)))
            rect(cx-13.5,cy-10.0,27.0,20.0,PALE if i==j else col,1.5)
            txt(cx,cy+2.3,"1" if i==j else f"{r:.3f}",7.1,
                DULL if i==j else ("#FFFFFF" if r>.934 else NAVY),False,"c")
        # Panel B: OOF delta + paired 95% CI
        low,mid,high=[float(ab[key][k]) for k in ["lo_pp","delta_pp","hi_pp"]]
        color=RUST if high<0 else TEAL
        line(xx(low),cy,xx(high),cy,color,1.15)
        for v in [low,high]:line(xx(v),cy-2.4,xx(v),cy+2.4,color,.95)
        dot(xx(mid),cy,2.5,color)
        txt(362,cy+2.4,f"{mid:+.3f}",6.9,color,True,"r")
        # Panel C: saved parameters across all five folds (horizontal bar)
        saved=int(ab[key]["saved_params"])/1e6
        if key=="multiscale":
            bcol,tcol=TEAL,TEAL
        elif high<0:
            bcol,tcol="#CE8E70",RUST
        else:
            bcol,tcol="#7AA8A1",DULL
        bw=saved*bscale
        rect(bx0+.4,cy-5.2,bw-.4,10.4,bcol,1.8)
        txt(bx0+bw+3.2,cy+2.4,f"{saved:.2f}",6.8,tcol,key=="multiscale","l")
    txt(100,159,"Pearson r  /  1,000 images",7.2,DULL,False,"c")
    txt(285,159,"Mean Δ acc (pp), paired 95% CI",7.2,DULL,False,"c")
    txt(432,159,"Across 5 folds (M)",7.2,DULL,False,"c")
    c.save()


def tradeoff():
    start("tradeoff",193)
    txt(2,11,"A    Parameters saved by removal",9.5,NAVY,True)
    txt(253,11,"B    Measured public scores",9.5,NAVY,True)
    txt(3,25,"Millions of parameters across five folds",7.8,DULL)
    txt(254,25,"Kaggle public accuracy (%)",7.8,DULL)
    for j, (row, name) in enumerate(zip(rows("ablation")[1:], ["DenseNet","Patch16","Multi-scale","SE-ResNeXt","Pure RGB"])):
        y=45+j*26
        saved=int(row["saved_params"])/1e6
        txt(58,y+3,name,8,NAVY,True,"r")
        rect(65,y-5,saved*.82,10,TEAL if j==2 else "#7297AD",1)
        txt(70+saved*.82,y+3,f"{saved:.2f}",8,NAVY,True)
    xx=lambda val:278+203*math.log(val/6)/math.log(650/6)
    yy=lambda val:157-(val-78.2)/2.8*125
    for v in [78.5,79,79.5,80,80.5,81]:
        line(278,yy(v),481,yy(v),LINE,.45)
        txt(274,yy(v)+2.5,f"{v:.1f}",7.35,DULL,False,"r")
    for v in [10,20,50,100,200,500]:
        txt(xx(v),169,str(v),7.2,DULL,False,"c")
    line(278,157,481,157,DULL)
    txt(379,184,"Inference parameters (millions, log scale)",7.7,DULL,False,"c")
    for x,y,label,dx,dy,col in [
                (540.69,79.6,"B6", -6,-6,RUST),(57.65,79,"Slim58",6,2,NAVY),
                (15.54,78.8,"Slim15",6,3,NAVY),(7.01,78.6,"Initial",5,10,NAVY),
                (7.01,79.6,"Full control",6,3,DULL),(7.01,80.6,"KD7 Full",6,3,TEAL)]:
        dot(xx(x),yy(y),3,col)
        txt(xx(x)+dx,yy(y)+dy,label,8,col,True,"r" if dx<0 else "l")
    line(xx(7.01),yy(79.6)-5,xx(7.01),yy(80.6)+5,TEAL,1)
    c.save()


if __name__=="__main__":
    architecture()
    redundancy()
    tradeoff()
