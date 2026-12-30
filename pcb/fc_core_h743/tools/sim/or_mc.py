# Mạch chọn nguồn ở mọi góc ngưỡng datasheet (VON -250..-80, VOFF 0..80 mV), quét USB và POWER 4,6-5,4 V theo hai chiều
import itertools,numpy as np
def run(fix,on3,off3,on4,off4):
    bad=0; n=0; w=9
    for v2 in np.arange(4.6,5.41,.05):
        s3=s4=False
        for v1 in list(np.arange(0,5.41,.02))+list(np.arange(5.4,-.01,-.02)):
            for _ in range(6):
                a=s3; c=v2-v1; s3=True if c<on3 else False if c>off3 else s3
                ce4=(v1 if s3 else 0.) if fix else v1; c=ce4-v2; s4=True if c<on4 else False if c>off4 else s4
            n+=1; out=max([v1-.13 if s3 else v1-.75,v2-.13 if s4 else v2-.75]); lost=max(v1,v2)-out
            if not(s3 or s4): bad+=1
            w=min(w,out)
    return bad,n,w
for fix in(0,1):
    r=[run(fix,*k) for k in itertools.product((-.25,-.08),(0.,.08),(-.25,-.08),(0.,.08))]; print('sua' if fix else 'cu ',': ca hai cung tat o %d/%d diem; +5V thap nhat %.2f V (POWER thap nhat 4,60 V, tai 1,2 A)'%(sum(x[0] for x in r),sum(x[1] for x in r),min(x[2] for x in r)))
