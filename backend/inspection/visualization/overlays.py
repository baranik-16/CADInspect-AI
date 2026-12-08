"""Render expected component locations in original image coordinates."""
import cv2
import numpy as np

COLORS={'PRESENT':(36,190,105),'MISSING':(230,48,48),'ANOMALOUS':(245,166,35),'UNCERTAIN':(62,154,235),'NOT_VISIBLE':(145,145,145)}


def render(image, ids, results, *, physical=False):
    out=image.copy(); height,width=ids.shape
    thick=max(2,round(max(height,width)/900)); scale=max(.5,max(height,width)/2600)
    for result in results:
        if result.status=='NOT_VISIBLE': continue
        y,x=np.nonzero(ids==result.stencil_id)
        if not len(x): continue
        x0,y0=int(x.min()),int(y.min()); x1,y1=int(x.max())+1,int(y.max())+1
        m=(ids[y0:y1,x0:x1]==result.stencil_id).astype(np.uint8)
        dashed = physical and result.status in ('MISSING','UNCERTAIN','ANOMALOUS')
        contours,_=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE if dashed else cv2.CHAIN_APPROX_SIMPLE)
        color=COLORS[result.status]
        # Draw significant islands individually, with one label per stencil ID.
        significant=sorted((c for c in contours if cv2.contourArea(c)>=25), key=cv2.contourArea, reverse=True)[:8]
        if not significant: continue
        if dashed:
            for c in significant:
                pts=c[:,0]+[x0,y0]
                length=max(5,thick*5)
                for start in range(0,len(pts),length*2):
                    cv2.polylines(out,[pts[start:start+length].astype(np.int32)],False,color,thick,cv2.LINE_AA)
        else:
            cv2.drawContours(out,significant,-1,color,thick,cv2.LINE_AA,offset=(x0,y0))
        bx,by,_,_=cv2.boundingRect(significant[0])
        text=f'{result.stencil_id}: {result.status}'
        tx=max(0,min(width-10,x0+bx)); ty=max(25,y0+by-8)
        cv2.putText(out,text,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),thick+4,cv2.LINE_AA)
        cv2.putText(out,text,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,scale,color,thick,cv2.LINE_AA)
    label='REAL | Projected CAD regions (not observed masks)' if physical else 'CAD | Expected component regions'
    cv2.rectangle(out,(0,0),(width,max(45,int(scale*45))),(20,25,30),-1)
    cv2.putText(out,label,(12,max(30,int(scale*32))),cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),thick,cv2.LINE_AA)
    return out
