# v0.9: đổi sang linh kiện mua được ở Taobao / thegioiic (chạy sau ed8.py)
s=open('sch_v08.py').read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a[:90]); s=s.replace(a,b)
r("fp='Fuse:Fuse_1206_3216Metric',lcsc='C126818'","fp='Fuse:Fuse_1812_4532Metric',lcsc='C163516'",2)
r("'Diode','SMF5V0A','SMF5.0A'","'Device','D_TVS','SMF5.0CA'",2); r("lcsc='C193402'","lcsc='C2980402'",2)
r("'Diode','SMF36A','SMF36A'","'Diode','SMF33A','SMF33A'"); r("lcsc='C374035'","lcsc='C353288'"); r("lcsc='C14709'","lcsc='C85831'")
r("SWF='Button_Switch_SMD:SW_Push_1P1T_NO_CK_KMR2'","SWF='fc_core:SW_HX_3x4x2-2P'"); r("lcsc='C221683'","lcsc='C720477'")
r("'Micro_SD_Card_Det2','microSD',216,118,fp='Connector_Card:microSD_HC_Molex_104031-0811',lcsc='C585350'","'Micro_SD_Card_Det1','microSD',216,118,fp='fc_core:microSD_MiSD-PP-9P-V2',mpn='MiSD-PP-9P-V2'")
r(" nc(J15.u('10'));",""); r("['rev',Q('0.8')]","['rev',Q('0.9')]")
open('sch.py','w').write(s)
