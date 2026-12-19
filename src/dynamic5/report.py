"""CSV, video frames and print elements shared by the two current reports."""
import base64
import csv
from html import escape
import io

import cv2


def ensure(test, message):
    if not test:
        raise ValueError(message)


def csvdata(rows):
    fields=dict.fromkeys(k for row in rows for k in row)
    out=io.StringIO(newline='')
    writer=csv.DictWriter(out,fieldnames=list(fields))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('utf-8-sig')


def frame(path,idx,cam=None):
    cap=cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
        ok,img=cap.read()
        ensure(ok and img.shape==(272,1440,3),str(path))
        if cam is not None:
            img=img[:,cam*480:(cam+1)*480]
        return img
    finally:
        cap.release()


def image_tag(img):
    ok,buf=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,93])
    ensure(ok,'Image compression')
    return '<img src="data:image/jpeg;base64,'+base64.b64encode(buf).decode()+'">'


def h(text):
    return escape(str(text))


class Document:
    """The active report defines the page header, the date and the PDF renderer."""

    def text(self,body,tag='p'):
        self.md.append({'h2':'### ','aside':'> '}.get(tag,'')+body)
        self.html.append(f'<{tag}>{h(body)}</{tag}>')

    def table(self,cols,rows,cls=''):
        out=[list(map(str,cols))]+[list(map(str,r)) for r in rows]
        ensure(all(len(r)==len(cols) for r in out),'Irregular table')
        self.html.append(f'<table class="{cls}">')
        md=[]
        for i,line in enumerate(out):
            tag='td' if i else 'th'
            self.html.append('<tr>'+''.join(f'<{tag}>{h(x)}</{tag}>' for x in line)+'</tr>')
            md.append('| '+' | '.join(line)+' |')
            if i==0:
                md.append('|'+'---|'*len(cols))
        self.md.append('\n'.join(md))
        self.html.append('</table>')

    def image(self,img,caption):
        self.html.append('<figure>'+image_tag(img)+'<figcaption>'+h(caption)+'</figcaption></figure>')
        self.md.append('영상 기록 · '+caption)

    def numbers(self,items):
        self.html.append('<div class="numbers">'+''.join(
            f'<div><span>{h(label)}</span><b>{h(value)}</b></div>' for label,value in items)+'</div>')
        self.md.append(' · '.join(f'{label} **{value}**' for label,value in items))
