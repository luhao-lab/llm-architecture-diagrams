"""Render a source-backed logical schedule without inventing timing measurements."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from llm_architecture_diagrams.rendering.graph import Canvas, Box, SpecError, palette
from llm_architecture_diagrams.rendering.primitives import fit_text, TEAL, MUTED, INK, LINE


def render_schedule(schedule):
    tracks=schedule['tracks']; tasks=schedule['tasks']; deps=schedule.get('dependencies',[])
    if not tracks or not tasks or not schedule.get('source'):
        raise SpecError('Logical schedule requires tracks, tasks and a source')
    track_ids=[t['id'] for t in tracks]
    if len(set(track_ids))!=len(track_ids):raise SpecError('Schedule track IDs must be unique')
    by_id={t['id']:t for t in tasks}
    if len(by_id)!=len(tasks):raise SpecError('Schedule task IDs must be unique')
    end=0
    for task in tasks:
        a,b=task['start'],task['end']
        if task['track'] not in track_ids or type(a) is not int or type(b) is not int or not 0<=a<b:
            raise SpecError('Logical schedule uses nonnegative ordinal interval boundaries')
        end=max(end,b)
    for track in track_ids:
        row=sorted((t for t in tasks if t['track']==track),key=lambda t:t['start'])
        if any(a['end']>b['start'] for a,b in zip(row,row[1:])):raise SpecError('Track intervals overlap')
    for dep in deps:
        a,b=by_id.get(dep['from']),by_id.get(dep['to'])
        if a is None or b is None or a['end']>b['start']:raise SpecError('Dependency consumes input before it is ready')
    width=max(1350,262+end*44); x0=220; w=width-x0-42; slot=w/end; start_y=155; pitch=104
    notes=schedule.get('notes',[])
    height=start_y+pitch*len(tracks)+87+25*len(notes)
    c=Canvas(width,height)
    fit_text(c,42,47,schedule['title'],width-84,30,700,TEAL,'start')
    c.text(42,77,'Source-backed logical execution order',15,500,MUTED,'start')
    c.text(width-42,77,'Slot lengths are illustrative',14,600,MUTED,'end')
    c.wire([(42,96),(width-42,96)],LINE,1,False)
    for i in range(end+1):
        x=x0+i*slot
        c.wire([(x,133),(x,start_y+pitch*len(tracks)-36)],'#E3E9E9',.8,False)
    boxes={}
    for i,track in enumerate(tracks):
        y=start_y+i*pitch
        fit_text(c,42,y+22,track['label'],x0-62,17,600,INK,'start')
        c.rect(x0,y,w,50,'#F5F7F7',LINE,.8,4)
        for task in tasks:
            if task['track']!=track['id']:continue
            left=x0+task['start']*slot+7; span=(task['end']-task['start'])*slot-14
            box=Box(left,y+4,span,42);boxes[task['id']]=box
            accent,tint,_=palette(task.get('kind'))
            c.rect(box.x,box.y,box.w,box.h,tint,accent,1.15,4)
            fit_text(c,box.x+box.w/2,box.y+25,task['label'],box.w-8,14,600,INK)
    # Source readiness is drawn at the boundary of the producing interval.
    for dep in deps:
        a,b=boxes[dep['from']],boxes[dep['to']]
        pa,pb=a.port('right'),b.port('left'); cross=(pa[0]+pb[0])/2
        if abs(pa[0]-pb[0]-(-14))<.1:
            cross+=4 if pb[1]<pa[1] else -4
        c.wire([pa,(cross,pa[1]),(cross,pb[1]),pb],palette('index')[0],1.45,True)
    ey=start_y+pitch*len(tracks)-20
    c.wire([(x0,ey),(x0+w,ey)],MUTED,1,True)
    c.text(x0+w/2,ey+23,'Logical order →',14,600,MUTED)
    c.text(42,ey+23,'Green arrows = readiness dependency',12,500,TEAL,'start')
    for i,note in enumerate(notes):
        fit_text(c,42,ey+53+25*i,note,width-84,14,500,INK,'start')
    fit_text(c,42,height-20,'Source: '+schedule['source'],width-84,11,400,MUTED,'start')
    return c.svg()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--schedule',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--no-png',action='store_true');a=p.parse_args()
    from llm_architecture_diagrams.rendering.atlas import save_view
    try:
        result=save_view(render_schedule(json.loads(a.schedule.read_text())),a.output,png=not a.no_png)
        print(json.dumps(result,ensure_ascii=False))
        if result['quality']=='failed':raise SystemExit(1)
    except (SpecError,ValueError,KeyError,OSError) as exc:p.error(str(exc))


if __name__=='__main__':main()
