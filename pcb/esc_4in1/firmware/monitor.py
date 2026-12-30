#!/usr/bin/env python3
"""Finite bench reader for the Machimito 4S stack.

python3 firmware/monitor.py --bus 1 --samples 10 --calibration my_board.json
Requires smbus2 and exclusive access to this instrument bus. Never run on a
bus driven by another master. Writes only ADS1115 conversion configuration
and sensor register pointers. No FC commands or actuator outputs.
Calibration format: {"A0":[scale,offset], ...} in V/V and V, applied after
the resistor model. Use two known voltages per input including cable loss.
"""
import argparse
import json
import math
import struct
import time


def read_adc(bus, addr, ch, small=False):
    # Single-ended mux 4..7. +/-4.096 V or +/-256 mV for the biased B- inputs.
    # 250 SPS, single shot, comparator disabled. MSB first.
    pga = 5 if small else 1
    cfg = 0x8000 | ((4 + ch) << 12) | (pga << 9) | 0x01A3
    bus.write_i2c_block_data(addr, 1, list(struct.pack('>H', cfg)))
    timeout = time.monotonic() + 0.035
    while time.monotonic() < timeout:
        time.sleep(.001)
        word = int.from_bytes(bus.read_i2c_block_data(addr, 1, 2), 'big')
        if word & 0x8000:
            if word != cfg:
                raise ValueError('configuration changed on ADS1115')
            raw = int.from_bytes(bus.read_i2c_block_data(addr, 0, 2), 'big', signed=True)
            if raw in (-32768, 32767):
                raise ValueError('ADC saturation')
            return raw * (0.256 if small else 4.096) / 32768.0
    raise TimeoutError('ADS1115 timeout')


def decode(key, a, vdd, calibration):
    # Five series resistors of 2.20 kOhm per pack, in the external pigtail.
    # MAIN is routed directly from a fused positive input. A0/B0 have a
    # 330k pull-up to avoid clipping negative battery return voltage.
    top = 100000 if key.startswith('MAIN') else 102200
    voltage = a * (1 + top / 15000)
    if key.endswith('0'):
        voltage += (a - vdd) * top / 330000
    gain, offset = calibration.get(key, [1, 0])
    return voltage * gain + offset


def assess(taps, main):
    if len(taps) != 5 or not all(math.isfinite(t) for t in list(taps) + [main]):
        return dict(valid=False, reason='missing measurement')
    cells = [v - u for u, v in zip(taps, taps[1:])]
    # Plausibility only, not battery limits or proof of cable identity.
    if main < 1 and max(map(abs, taps)) < .5:
        return dict(valid=False, reason='absent')
    if main < 5 or abs(main - taps[-1]) > .65:
        return dict(valid=False, reason='check balance and main leads')
    if abs(taps[0]) > .35 or not all(1.0 < c < 4.55 for c in cells):
        return dict(valid=False, reason='check polarity, open tap or cell fault')
    return dict(valid=True, cell_V=[round(v, 3) for v in cells],
                min_V=round(min(cells), 3), spread_mV=round(1000*(max(cells)-min(cells))),
                pack_V=round(sum(cells), 3), negative_V=round(taps[0], 3))


def sample(bus, vdd, calibration):
    result = {}
    for i, p in enumerate('AB'):
        try:
            raw = [read_adc(bus, 0x4a, i, True)]
            raw.extend(read_adc(bus, 0x48+i, j) for j in range(4))
            taps = [decode(p+str(j), a, vdd, calibration) for j, a in enumerate(raw)]
            main = decode('MAIN'+p, read_adc(bus, 0x4a, i+2), vdd, calibration)
            result[p] = dict(assess(taps, main), main_V=round(main, 3),
                             taps_V=[round(v, 4) for v in taps])
        except (OSError, ValueError) as exc:
            result[p] = dict(valid=False, reason=str(exc))
    for j in range(4):
        try:
            data = bus.read_i2c_block_data(0x4c+j, 0, 2)
            temp = int.from_bytes(data, 'big', signed=True) / 256.0
            result['M%d_C' % (j+1)] = temp if -55 <= temp <= 125 else None
        except OSError:
            result['M%d_C' % (j+1)] = None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bus', required=True, type=int)
    parser.add_argument('--vdd', type=float, default=3.3)
    parser.add_argument('--samples', type=int, default=1)
    parser.add_argument('--calibration')
    args = parser.parse_args()
    if not (1 <= args.samples <= 10000 and 3.0 <= args.vdd <= 3.6):
        parser.error('samples 1..10000 and vdd 3.0..3.6 required')
    calibration = {}
    if args.calibration:
        with open(args.calibration) as fh:
            calibration = json.load(fh)
    from smbus2 import SMBus
    with SMBus(args.bus) as bus:
        time.sleep(.5)
        for _ in range(args.samples):
            print(json.dumps(sample(bus, args.vdd, calibration), allow_nan=False), flush=True)
            time.sleep(.2)


if __name__ == '__main__':
    main()
