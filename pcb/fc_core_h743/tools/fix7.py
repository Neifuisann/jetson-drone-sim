# v0.7: bỏ SW1 và đoạn dây NRST chạy từ nút tới MCU, giữ C25 sát chân 14
import pcbnew,sys
b=pcbnew.LoadBoard(sys.argv[1]); f=lambda p:(p.x/1e6-100,p.y/1e6-60); L=0; n=0
b.Delete(b.FindFootprintByReference('SW1'))
for t in list(b.GetTracks()):
    if t.GetNetname()=='/NRST' and min(f(t.GetStart())[0],f(t.GetEnd())[0])<40.6: L+=t.GetLength()/1e6; n+=1; b.Delete(t)
print('bo day NRST: %.1f mm, %d doan/via'%(L,n)); pcbnew.ZONE_FILLER(b).Fill(b.Zones()); pcbnew.SaveBoard(sys.argv[2],b)
