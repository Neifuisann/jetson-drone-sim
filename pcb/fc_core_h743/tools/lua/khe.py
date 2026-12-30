# khe hở thật: nét chữ tên linh kiện <-> pad, và nét chữ <-> nét lụa khác
import pcbnew,sys
b=pcbnew.LoadBoard(sys.argv[1]); m=1e6; F=pcbnew.F_SilkS
pads=[(f.GetReference()+'.'+p.GetNumber(),p.GetEffectiveShape(pcbnew.F_Cu),p.GetBoundingBox()) for f in b.GetFootprints() for p in f.Pads() if p.IsOnLayer(pcbnew.F_Cu)]
silk=[(f.GetReference(),g.GetEffectiveShape(F),g.GetBoundingBox()) for f in b.GetFootprints() for g in f.GraphicalItems() if g.GetLayer()==F and g.GetClass()=='PCB_SHAPE']+[(g.GetParentGroup().GetName() if g.GetParentGroup() else '?',g.GetEffectiveShape(F),g.GetBoundingBox()) for g in b.GetDrawings() if g.GetLayer()==F]
T=[(f.GetReference(),f.Reference().GetEffectiveTextShape(),f.Reference().GetBoundingBox()) for f in b.GetFootprints() if f.Reference().GetLayer()==F and f.Reference().IsVisible()]
def run(A,lim,n):
    o=[]
    for r,s,q in T:
        z=pcbnew.BOX2I(q.GetPosition(),q.GetSize()); z.Inflate(int(.4*m))
        for a,t,bb in A:
            if a==r and n=='chữ-chữ' or not z.Intersects(bb): continue
            lo,hi=0,int(.4*m)
            if not s.Collide(t,hi): continue
            while hi-lo>2000:
                c=(lo+hi)//2
                if s.Collide(t,c): hi=c
                else: lo=c
            o.append((round(hi/m,3),r,a))
    o.sort(); print(n,'nhỏ nhất',o[:6],'| dưới',lim,':',sum(x[0]<lim for x in o))
print(len(T),'tên, góc',{f.Reference().GetTextAngleDegrees() for f in b.GetFootprints() if f.Reference().GetLayer()==F and f.Reference().IsVisible()}); run(pads,.05,'chữ-pad'); run(silk,.1,'chữ-nét'); run(T,.12,'chữ-chữ')
