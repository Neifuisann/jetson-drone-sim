# BOM + tọa độ hàn cho JLCPCB, kèm BOM đầy đủ có giá và tồn kho (tra trực tiếp). Dùng: dat_hang.py <netlist> <bo> <thư mục ra>
import json,re,subprocess,sys,csv,collections,concurrent.futures as cf,pcbnew
net,brd,out=sys.argv[1:4]; mm=1e6
def parse(s):
    st=[[]]
    for q,a in re.findall(r'"((?:\\.|[^"\\])*)"|([()]|[^\s()"]+)',s):
        if a=='(' : st.append([])
        elif a==')': x=st.pop(); st[-1].append(x)
        else: st[-1].append(a or q)
    return st[0][0]
g=lambda t,n:[k for k in t if isinstance(k,list) and k and k[0]==n]
R=parse(open(net).read()); G=collections.OrderedDict()
for c in g(g(R,'components')[0],'comp'):
    f=g(c,'footprint')[0][1].split(':')[1]; l=''.join(x[2] for x in g(g(c,'fields')[0],'field') if x[1][1]=='LCSC' and len(x)>2) if g(c,'fields') else ''
    m=''.join(x[2] for x in g(g(c,'fields')[0],'field') if x[1][1]=='MPN' and len(x)>2) if g(c,'fields') else ''
    if not l and m: l='mua ngoài: '+m      # không có ở LCSC
    if l: G.setdefault(l,[]).append((g(c,'ref')[0][1],g(c,'value')[0][1],f))
    elif 'Mounting' not in f: print('THIEU MA',c[1])
def look(c):
    if c.startswith('mua'): return c,None
    for _ in range(3):
        try:
            j=json.loads(subprocess.run(['curl','-s','-m','20','-X','POST','-H','User-Agent: Mozilla/5.0','-H','Content-Type: application/json','-d',json.dumps({'keyword':c,'currentPage':1,'pageSize':10}),'https://jlcpcb.com/api/overseas-pcb-order/v1/shoppingCart/smtGood/selectSmtComponentList/v2'],capture_output=True,text=True).stdout)
            return c,[x for x in j['data']['componentPageInfo']['list'] if x['componentCode']==c][0]
        except Exception: pass
    return c,None
with cf.ThreadPoolExecutor(4) as ex: I=dict(ex.map(look,G))
def gia(x,n):
    p=[q['productPrice'] for q in x['componentPrices'] if q['startNumber']<=n<=(q['endNumber'] if q['endNumber']>0 else 1e12)]; return p[0] if p else x['componentPrices'][0]['productPrice']
key=lambda r:(re.match(r'\D+',r)[0],int(re.search(r'\d+',r)[0])); rows=[]; tot={2:0,5:0}
for c,L in G.items():
    x=I[c]; n=len(L); refs=sorted((a for a,_,_ in L),key=key); v=L[0][1] if len({q[1] for q in L})==1 else x and x['componentModelEn'] or L[0][1]
    if x:
        for k in tot: tot[k]+=n*k*gia(x,n*k)
    if c.startswith('mua'): v=c.split(': ')[1]
    rows.append([refs,v,L[0][2],c,n,x])
rows.sort(key=lambda r:key(r[0][0]))
with open(out+'/BOM_JLCPCB.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['Comment','Designator','Footprint','JLCPCB Part #'])
    for refs,v,fp,c,n,x in rows: w.writerow([x['componentModelEn'] if x else v,','.join(refs),fp,c if x else ''])
with open(out+'/BOM_day_du.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['Ký hiệu','Giá trị','Mã hãng (tìm trên Taobao)','Hãng','Vỏ','Mã LCSC','Số con / bo','Số con cho 5 bo','Giá 1 con khi mua cho 5 bo (USD)','Thành tiền 5 bo (USD)','Kho JLCPCB','Loại'])
    for refs,v,fp,c,n,x in rows: p=gia(x,5*n) if x else 0; w.writerow([' '.join(refs),v,x['componentModelEn'] if x else v,x and x['componentBrandEn'],x and x['componentSpecificationEn'],c,n,5*n,p,round(5*n*p,3),x and x['stockCount'],'Basic' if x and x['componentLibraryType']=='base' else 'Extended'])
# góc xoay: thư viện JLCPCB khác KiCad ở một số vỏ (bảng của cộng đồng KiCad, JLCKicadTools)
import json,os
ROT=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'goc_xoay_lcsc.json')))   # góc bù theo mã LCSC, tính bằng kiem/rot.py
b=pcbnew.LoadBoard(brd); k=0
with open(out+'/CPL_JLCPCB.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['Designator','Mid X','Mid Y','Layer','Rotation']); have={r for q in rows for r in q[0]}
    for p in sorted(b.GetFootprints(),key=lambda p:key(p.GetReference())):
        r=p.GetReference()
        if r not in have: continue
        n=str(p.GetFPID().GetLibItemName()); a=(p.GetOrientationDegrees()+ROT.get(p.GetFieldText('LCSC') if p.HasField('LCSC') else '',0))%360
        q=p.GetPosition(); w.writerow([r,'%.4fmm'%(q.x/mm),'%.4fmm'%(-q.y/mm),'Top' if p.GetLayer()==pcbnew.F_Cu else 'Bottom','%g'%a]); k+=1
j=sum(len(list(p.Pads())) for p in b.GetFootprints() if p.GetReference() in have); ext=[r for r in rows if r[5] and r[5]['componentLibraryType']!='base']
print('ma',len(rows),'extended',len(ext),'con/bo',sum(r[4] for r in rows),'toa do',k,'moi han',j)
for n in tot: print(n,'bo: linh kien %.2f USD'%tot[n],'| phi JLC economic ~ %.2f'%(8.18+1.53+3.07*len(ext)+.0016*j*n),'| standard ~ %.2f'%(25.56+8.21+1.53*len(rows)+.0016*j*n+16.42+4.93*2))
print('khong tra duoc',[r[3] for r in rows if not r[5]],'| kho < 10 bo',[(r[3],r[1],r[4],r[5]['stockCount']) for r in rows if r[5] and r[5]['stockCount']<10*r[4]]); print('dat nhat',sorted([(round(r[4]*gia(r[5],5*r[4]),2),r[1]) for r in rows if r[5]],reverse=True)[:8])
