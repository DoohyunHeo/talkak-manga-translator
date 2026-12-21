"""밖글로 오탐된 원고 그림 선을 원고 픽셀만으로 보수적으로 걸러낸다."""
import math
import unicodedata
from copy import copy

import cv2
import numpy as np


def _box(text, w, h):
    if text.text_box is None or len(text.text_box) < 4:
        return None
    p = [float(v) for v in text.text_box[:4]]
    if not all(map(math.isfinite,p)):
        return None
    x,y = map(math.floor,p[:2]); r,b = map(math.ceil,p[2:])
    return (x,y,r,b) if 0 <= x < r <= w and 0 <= y < b <= h else None


def _tiny_reading(text):
    """OCR 형태는 후보 자격만 본다. 짧은 글자 결과만으로 그림 오탐을 단정하지 않는다."""
    word = tuple(c for c in unicodedata.normalize("NFKC",text.original_text or "") if not c.isspace())
    if not (1 <= len(word) <= 2 and len(set(word)) == 1 and all("\u3041" <= c <= "\u3096" for c in word)):
        return False
    if any(getattr(text,k,None) for k in ("user_edited","look_chosen","line_box","keeps_breaks","style_choice",
                                        "font_choice","size_choice","weight_choice","offset_choice")):
        return False
    return True


def _dominant(gray,box,threshold):
    x,y,r,b = box
    ink = gray <= threshold
    _, ids, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8),connectivity=8)
    inside = ids[y:b,x:r]
    q = np.bincount(inside.ravel(),minlength=len(stats))
    q[0]=0
    amount = int(q.sum())
    short = min(r-x,b-y)
    if amount < max(12,short) or amount * 4 > 3*(b-y)*(r-x):
        return None
    number = int(np.argmax(q))
    if q[number]*4 < 3*amount:
        return None
    # 독립적으로 그려진 작은 먹 덩어리가 따로 있으면 제외하지 않는다.
    for j, (sx,sy,sw,sh,area) in enumerate(stats[1:],1):
        if (j!=number and q[j]==area and area>=max(6,short*short/16) and
                sw>=short/5 and sh>=short/5):
            return None
    dominant = ids==number
    pad = max(3,round(short*.10))
    sides = (int(dominant[:y-pad,:].sum()),int(dominant[b+pad:,:].sum()),
             int(dominant[:,:x-pad].sum()),int(dominant[:,r+pad:].sum()))
    touched = frozenset(i for i,a in enumerate(sides) if a>=pad*2)
    if len(touched)<2:
        return None
    return dominant[y:b,x:r],touched


def artwork_continues(gray,rect):
    """두 밝기 임계 마스크 모두에서 같은 주 그림 성분이 두 변 이상 밖으로 이어져야 한다."""
    x,y,r,b=rect; h,w=gray.shape
    short=min(r-x,b-y)
    pad=max(12,round(short/3))
    if short<12 or (r-x)*(b-y)>gray.size/12 or not (pad<=x and pad<=y and r+pad<=w and b+pad<=h):
        return False
    region=gray[y-pad:b+pad,x-pad:r+pad]
    local=(pad,pad,pad+r-x,pad+b-y)
    dark=_dominant(region,local,96)
    mid=_dominant(region,local,128)
    if dark is None or mid is None or len(dark[1]&mid[1])<2:
        return False
    return int((dark[0]&mid[0]).sum())*5 >= int(dark[0].sum())*4


def protected_artwork_view(page):
    """저장된 OCR·번역 기록은 건드리지 않고 2단계 작업 뷰만 걸러낸다."""
    img=page.image_rgb
    if (img is None or img.ndim!=3 or img.shape[2]!=3 or img.dtype!=np.uint8 or
            not any(_tiny_reading(t) for t in page.freeform_texts)):
        return page
    h,w,_=img.shape
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    peers=[(id(e),_box(e,w,h)) for e in page.text_elements()]
    keys=page.line_numbers()
    if len(set(keys.values()))!=len(keys):
        return page
    keep=[]
    erased_boxes=[]
    for t in page.freeform_texts:
        q=keys.get(id(t),'')
        if not q.startswith('f') or not _tiny_reading(t):
            keep.append(t);continue
        rect=_box(t,w,h)
        if rect is None:
            keep.append(t);continue
        x,y,r,b=rect
        # 후보 가까이 다른 글자나 보존 상자가 있으면 제외하지 않는다.
        if any(d is not None and i!=id(t) and min(r+2,d[2])>max(x-2,d[0]) and
               min(b+2,d[3])>max(y-2,d[1]) for i,d in peers):
            keep.append(t);continue
        if not artwork_continues(gray,rect):
            keep.append(t);continue
        erased_boxes.append(list(t.text_box))
    if not erased_boxes:
        return page
    view=copy(page)
    view.freeform_texts=keep
    view.line_keys={id(e):keys[id(e)] for e in view.text_elements()}
    view.untouched_boxes=[*page.untouched_boxes,*erased_boxes]
    return view
