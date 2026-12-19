"""Measure part, fixtures and visible barrier from one calibrated RGB image only."""
import cv2
import numpy as np
from hard5.spec import TASKS
FOCAL=96/np.tan(np.deg2rad(35.5)/2)

def xyz(x,y,z):
    return [.55+(x-95.5)*(1.10-z)/FOCAL,(95.5-y)*(1.10-z)/FOCAL]

def components(mask,box,minimum):
    x,y,right,bottom=box
    img=mask[y:bottom,x:right].astype(np.uint8)
    rows=cv2.connectedComponentsWithStats(img,connectivity=8)[2][1:]
    return sorted([(x+a+(w-1)/2,y+b+(h-1)/2,int(w),int(h),int(n)) for a,b,w,h,n in rows if n>=minimum],
                  key=lambda p:p[-1],reverse=True)

def features(rgb,task):
    if rgb.shape!=(192,192,3) or rgb.dtype!=np.uint8 or task not in TASKS:raise ValueError('Invalid visual tensor')
    r,g,b=rgb.astype(np.float32).transpose(2,0,1)
    red=(r>76)&(r>1.88*g)&(r>1.65*b)
    green=(g>65)&(g>1.42*r)&(g>1.36*b)
    blue=(b>45)&(b>1.48*g)&(b>1.63*r)
    sort=task in ('color','size')
    # All octants share the same search area. Identify the two marked bins
    # by the blue rails surrounding each coloured floor, never by a Y split.
    box=(19,12,175,181)
    def candidates(red_mask):
        items=[]
        for mask,sign in [(red_mask,-1),(green,1)]:
            if sign==1 and task!='color':continue
            for x,y,w,h,n in components(mask,box,9):
                if min(w,h)<4 or max(w,h)>20 or min(w,h)<max(w,h)*.59:continue
                if (y<18 and x<116) or (x<48 and y<139):continue
                i,j=round(x),round(y)
                rail=int(blue[max(0,j-17):j+18,i-17:i+18].sum())
                items.append((x,y,w,h,n,sign,rail))
        return sorted(items,key=lambda a:a[4],reverse=True)
    items=candidates(red)
    def group(items):
        bins=sorted(items,key=lambda a:-a[6])[:2] if sort else []
        part=[a for a in items if a not in bins and 4<=a[2]<=13 and a[3]<=13]
        return part,bins
    part,bins=group(items)
    if not part or (sort and len(bins)<2):
        fallback=red|((r>135)&(r>1.21*g)&(r>1.22*b)&(np.abs(g-b)<34))
        if len(bins)==2:
            part=[a for a in candidates(fallback) if max(a[2:4])<=13
                  and all(np.hypot(a[0]-q[0],a[1]-q[1])>36 for q in bins)]
        else:
            part,bins=group(candidates(fallback))
    if not part:raise ValueError('Cannot localize part '+task)
    def code(item,threshold):
        if task=='color':return item[5]
        if task=='size':return 1 if item[4]>=(54 if threshold==8 else 148) else -1
        return 0
    pick=xyz(*part[0][:2],.276);attr=code(part[0],8)
    if sort:
        if len(bins)!=2:raise ValueError('Both bins required')
        across=abs(bins[0][0]-bins[1][0])>abs(bins[0][1]-bins[1][1])
        first,second=sorted(bins,key=lambda a:a[0] if across else -a[1])
        left,right=xyz(*first[:2],.204),xyz(*second[:2],.204)
        l,t=code(first,12),code(second,12)
    else:
        if task=='panel':
            # Ignore the dark solar cells on the lifted item. Measure the blue chassis rim.
            blue=blue.copy()
            a,b0=map(round,part[0][:2])
            blue[b0-19:b0+20,a-19:a+20]=False
        parts=components(cv2.morphologyEx(blue.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)),box,9)
        if not parts:raise ValueError(f'Missing {task} fixture')
        x,y=parts[0][:2]
        left=right=xyz(x,y,{'fit':.232,'stack':.240,'panel':.236}[task])
        l=t=0
    yellow=(r>147)&(g>128)&(b<.48*g)&(g>.68*r)&(r>.82*g)
    size=0.
    for cx,cy,w,h,n in components(yellow,(12,4,181,189),17):
        span=max(w,h)
        if span>=6 and min(w,h)>=4 and n>=w*h*.49:
            size=(span-30.3)/4.75+1 if sort else (span-8.4)/4.25+1
            size=float(np.clip(size,.5,5.5))
            break
    return np.array([*pick,*left,*right,attr,l,t,size],dtype=np.float32)


def observe(rgb,task):
    """Predeclared missing-detection path. Never use a scene label or replace the episode."""
    if rgb.shape!=(192,192,3) or rgb.dtype!=np.uint8 or task not in TASKS:raise ValueError('Invalid sensor input')
    try:return features(rgb,task),''
    except ValueError as e:
        if not str(e).startswith(('Cannot localize part','Both bins required','Missing ')):raise
        return np.array([.55,0.,.55,0.,.55,0.,0.,0.,0.,0.],np.float32),str(e)
