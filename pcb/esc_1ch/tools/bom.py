"""Hai danh sách mua: ESC (4 bo) và bo chia nguồn (1 bo), giá LCSC tra trực tiếp. Dùng: bom.py <thư mục ra>"""
import csv,json,subprocess,sys,re,concurrent.futures as cf,mach
V=json.load(open('vitri.json')); P=mach.make(V['rows'],V['chan']); out=sys.argv[1]
def look(c):
    for _ in range(3):
        try:
            j=json.loads(subprocess.run(['curl','-s','-m','15','-X','POST','-H','User-Agent: Mozilla/5.0','-H','Content-Type: application/json','-d',json.dumps({'keyword':c,'currentPage':1,'pageSize':10}),'https://jlcpcb.com/api/overseas-pcb-order/v1/shoppingCart/smtGood/selectSmtComponentList'],capture_output=True,text=True).stdout)
            return c,[x for x in j['data']['componentPageInfo']['list'] if x['componentCode']==c][0]
        except Exception: pass
    return c,None
I=dict(cf.ThreadPoolExecutor(4).map(look,sorted({p.lcsc for p in P.values() if p.lcsc})))
def gia(x,n):
    q=[a['productPrice'] for a in x['componentPrices'] if a['startNumber']<=n<=(a['endNumber'] if a['endNumber']>0 else 1e12)]; return q[0] if q else x['componentPrices'][0]['productPrice']
key=lambda r:(re.match(r'\D+',r)[0],int(re.search(r'\d+',r)[0]))
NOTE={'C534274':'bạn mua ngoài khoảng 4.000 đ/con','C54423134':'tương đương: FD6288Q (Fortior), JSM6288Q C19077370, 6288Q-MNS C49424413','C42376901':'đầu JST-GH 8 chân nằm ngang'}
for side,ten,k in(('F','BOM_1_ESC_4bo',4),('B','BOM_2_chia_nguon_1bo',1)):
    G={}
    for r,p in P.items():
        if p.side==side and p.lcsc: G.setdefault(p.lcsc,[]).append(p)
    T=0; n=0
    with open(f'{out}/{ten}.csv','w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['Ký hiệu trên bo','Giá trị','Vỏ','Mã hãng (tìm mua)','Hãng','Mã LCSC','Số con mỗi bo','Tổng cần','Giá 1 con (USD)','Thành tiền (USD)','Kho LCSC/JLC','Ghi chú'])
        for c,L in sorted(G.items(),key=lambda q:key(q[1][0].ref)):
            x=I[c]; m=len(L)*k; g=gia(x,m) if x else 0; T+=g*m; n+=len(L)
            w.writerow([' '.join(sorted((p.ref for p in L),key=key)),L[0].name,L[0].fp.split(':')[1],x['componentModelEn'] if x else '?',x and x['componentBrandEn'],c,len(L),m,g,round(g*m,3),x and x['stockCount'],NOTE.get(c,'')])
            print(ten,L[0].name,'|',x and x['componentModelEn'],'|',x and x['componentSpecificationEn'],'|',len(L),m,g,x and x['stockCount'])
        w.writerow(['Tổng','','','','','',n,n*k,'',round(T,2)])
    print('==',ten,n,'con/bo, tổng %.2f USD'%T,'| trừ FET %.2f'%(T-sum(gia(I[p.lcsc],24)*k for q in G.values() for p in q if p.name[:3]=='BSC' and I[p.lcsc])))
