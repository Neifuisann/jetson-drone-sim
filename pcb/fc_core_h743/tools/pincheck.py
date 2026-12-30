# so từng chân MCU trong netlist với khai báo của PX4 fmu-v6c
import re,sys
from sx import *
S='/tmp/claude-1000/s/685193980933/scratchpad/'; sys.argv=['x',S+'new.net']; exec(open(S+'net.py').read())
P=pins(sym('MCU_ST_STM32H7','STM32H743VITx')); D='/home/neifui/src/px4_v118_test/boards/px4/fmu-v6c/'
pad={v[3]:k for k,v in P.items()}; at={p:k.lstrip('/') for k,v in nets.items() for r,p,_ in v if r=='U1'}
b=open(D+'nuttx-config/include/board.h').read(); exp={}
def d(sig,rx):
    m=re.search(r'#define\s+'+rx+r'\b.*?/\*\s*(P[A-K]\d+)',b); exp[sig]=m[1] if m else None
for s,u in(('GPS','USART1'),('TELEM1','UART7'),('TELEM2','UART5'),('TELEM3','USART2'),('RC','USART6'),('CONSOLE','USART3')):
    d(s+'_TX','GPIO_%s_TX'%u); d(s+'_RX','GPIO_%s_RX'%u)
d('ESC_TLM','GPIO_UART8_RX')
for n in '12':
    d('CAN%s_TX'%n,'GPIO_CAN%s_TX'%n); d('CAN%s_RX'%n,'GPIO_CAN%s_RX'%n)
for n in '124': d('I2C%s_SCL'%n,'GPIO_I2C%s_SCL'%n); d('I2C%s_SDA'%n,'GPIO_I2C%s_SDA'%n)
for s,u in(('CK','CK'),('CMD','CMD'),('D2','D2')): d('SD_'+s,'GPIO_SDMMC2_'+u)
exp.update(SD_D0='PB14',SD_D1='PB15',SD_D3='PB4')   # chân cố định của SDMMC2 (datasheet)
d('SPI1_SCK','GPIO_SPI1_SCK'); d('SPI1_MISO','GPIO_SPI1_MISO'); d('SPI1_MOSI','GPIO_SPI1_MOSI')
t=open(D+'src/timer_config.cpp').read(); t=t[t.index('timer_io_channels['):]
for i,(p,n) in enumerate(re.findall(r'GPIO::Port([A-K]), GPIO::Pin(\d+)',t)): exp['M%d'%(i+1)]='P'+p+n
c=open(D+'src/board_config.h').read()
for s,m in(('BATT_I','BATTERY1_CURRENT'),('BATT_V','BATTERY1_VOLTAGE'),('BATT2_V','BATTERY2_VOLTAGE'),('BATT2_I','BATTERY2_CURRENT'),('SENSE_5V','SCALED_V5')): exp[s]=re.search('ADC_%s_CHANNEL\\s*/\\* (P\\w+)'%m,c)[1]
bad=0
for s,p in exp.items():
    q=[k for k,v in at.items() if v==s]; ok=p and [pad[p]]==q; bad+=not ok
    if not ok: print('SAI',s,'PX4',p,'bo',[P[k][3] for k in q])
print('so chan voi fmu-v6c:',len(exp),'chan, sai',bad)
io=[k for k,v in P.items() if re.match('P[A-H]\\d',v[3])]; free=[P[k][3] for k in sorted(io,key=int) if at.get(k,'unc').startswith('unc')]
print('GPIO dung',len(io)-len(free),'/',len(io),'con trong',len(free),free)
